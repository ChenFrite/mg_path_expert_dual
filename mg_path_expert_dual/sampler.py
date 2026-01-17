from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL.Image import Image
from tqdm import tqdm
from transformers import LogitsProcessorList, TemperatureLogitsWarper, TopKLogitsWarper

from mg_path_expert_dual.lm.base import BaseMarioLM
from mg_path_expert_dual.prompter import Prompter, PromptSpec
from mg_path_expert_dual.simulator import Simulator
from mg_path_expert_dual.utils import (
    convert_level_to_png,
    load_level,
    save_level,
    trim_level,
    view_level,
)
from utils import ExpertConfig

from transformers import LogitsProcessor

class VocabMaskProcessor(LogitsProcessor):
    """Hard vocabulary constraint: set logits of disallowed tokens to -inf."""
    def __init__(self, allowed_token_ids: torch.Tensor):
        super().__init__()
        self.allowed_token_ids = allowed_token_ids.long().cpu()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # scores: [B, V]
        allowed = self.allowed_token_ids.to(scores.device)
        mask = torch.ones_like(scores, dtype=torch.bool)
        mask[:, allowed] = False
        return scores.masked_fill(mask, float("-inf"))

@dataclass
class SampleOutput:
    level: Optional[List[str]]
    prompt: Optional[str] = None
    img: Optional[Image] = None
    sample_predictions_str: Optional[List[str]] = None
    sample_predictions_img: Optional[Image] = None
    level_tensor: Optional[torch.Tensor] = None
    sample_predictions_tensor: Optional[torch.Tensor] = None

    @classmethod
    def create(
        cls,
        level_tensor: torch.Tensor,
        sample_predictions_tensor: torch.Tensor,
        tokenizer,
        prompter: Optional[Prompter] = None,
    ) -> SampleOutput:
        # batch = 1
        level = None
        img = None

        try:
            level = view_level(level_tensor, tokenizer)
            img = convert_level_to_png(level)[0]
        except Exception as e:
            print(
                f"Failed to generate string or image representation for full level! Got error {e}"
            )
            level = None
            img = None
        try:
            sample_predictions_str = view_level(sample_predictions_tensor, tokenizer)
            sample_predictions_img = convert_level_to_png(sample_predictions_str)[0]
        except Exception as e:
            print(
                f"Failed to generate string or image representation for sampled predictions! Got error {e}"
            )
            sample_predictions_str = None
            sample_predictions_img = None

        prompt = None
        if prompter is not None:
            prompt = prompter(level_tensor)[0]

        return SampleOutput(
            level,
            prompt,
            img,
            sample_predictions_str,
            sample_predictions_img,
            level_tensor,
            sample_predictions_tensor,
        )

    @classmethod
    def from_level_predictions(
        cls,
        level: torch.Tensor,
        sample_predictions: torch.Tensor,
        tokenizer,
        prompter: Optional[Prompter] = None,
    ) -> Union[SampleOutput, List[SampleOutput]]:
        level_tensor = trim_level(level).squeeze().detach().cpu()
        sample_predictions_tensor = (
            trim_level(sample_predictions).squeeze().detach().cpu()
        )

        if len(level_tensor.shape) == 1:
            return SampleOutput.create(
                level_tensor, sample_predictions_tensor, tokenizer, prompter
            )

        out = []
        for _level_tensor, _sample_predictions_tensor in zip(
            level_tensor, sample_predictions_tensor
        ):
            sample_output = SampleOutput.create(
                _level_tensor, _sample_predictions_tensor, tokenizer, prompter
            )
            out.append(sample_output)
        return out

    def save(self, filename: str) -> str:
        save_level(self.level, filename)

    @classmethod
    def load(cls, filename: str) -> SampleOutput:
        level = load_level(filename)
        return SampleOutput(level=level)

    def play(self):
        simulator = Simulator(level=self.level)
        simulator.interactive()

    def run_astar(self, render=True):
        simulator = Simulator(level=self.level)
        simulator.astar(render)


class GPTSampler:
    def __init__(
        self,
        mario_lm: BaseMarioLM,
        temperature: float = 2.0,
        top_k: int = 16,
        context_len: int = 700,
        use_tqdm: bool = False,
        use_argmax: bool = False,
        expert_cfg: Optional[ExpertConfig] = None,
    ):
        self.mario_lm = mario_lm
        self.temperature = temperature
        self.top_k = top_k
        self.context_len = context_len
        self.use_tqdm = use_tqdm
        self.use_argmax = use_argmax
        self.logits_processor = LogitsProcessorList()
        self.logits_warper = LogitsProcessorList(
            [
                TopKLogitsWarper(top_k),  # number of characters
                TemperatureLogitsWarper(temperature),
            ]
        )
        
        #if not provided, build one
        self.expert_cfg = expert_cfg or ExpertConfig(
            tokenizer=self.mario_lm.tokenizer,
            device=self.device,
        )

    @property
    def device(self) -> torch.device:
        return self.mario_lm.device
    def step(
        self,
        seed: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        logits_warper: Optional[LogitsProcessorList] = None,
        logits_processor: Optional[LogitsProcessorList] = None,  # NEW
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            attention_mask = torch.ones_like(seed).to(seed.device)
            input_ids = seed
            out = self.mario_lm.lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                token_type_ids=None,
            )
            logits = out.logits.detach()
            if len(logits.shape) == 2:
                logits = logits.view(1, 1, -1)
            next_token_logits = logits[:, -1, :]

            if self.use_argmax:
                next_tokens = next_token_logits.argmax(-1)
            else:
                proc = logits_processor if logits_processor is not None else self.logits_processor
                next_token_scores = proc(input_ids, next_token_logits)
                #next_token_scores = self.logits_warper(input_ids, next_token_scores)
                warper = logits_warper if logits_warper is not None else self.logits_warper
                next_token_scores = warper(input_ids, next_token_scores)

                probs = torch.nn.functional.softmax(next_token_scores, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        return next_tokens, encoder_hidden_states

    #
    # Core Modification: Added encoder_hidden_states and encoder_attention_mask parameters
    #同時提取 Hidden 與 Mask：在隨機採樣路徑中，明確從 prompter 的 5 元組回傳值中取出 out[1] (hidden) 和 out[4] (mask)。
    #
    #批次對齊 (Batch Alignment)：使用了 torch.stack，確保如果 Batch Size > 1，對應的 Mask 也會形成 [Batch, 5] 的張量。
    #Cross-Attention 屏蔽效果：當 encoder_attention_mask 被傳入 self.step 後，GPT2 內部的 Cross-Attention 會自動忽略那些 mask=0 的特徵 Token，實現真正的「缺失特徵忽略」。
    def sample(
        self,
        seed: Union[Optional[torch.Tensor], Optional[SampleOutput]] = None,
        prompts: Optional[List[str]] = None,
        num_steps: int = 1,
        encoder_hidden_states: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        return_tensor: bool = False,
        sample_mode: int = 0,
        collapse_mode: int = 0,        # NEW
        masked_loss_mode: int = 0,     # NEW
    ):
        # ✅ expert_cfg check: OK to be here
        if sample_mode != 0 and self.expert_cfg is None:
            raise RuntimeError("expert_cfg is None. Pass ExpertConfig() to GPTSampler or build it in __init__.")

        self.mario_lm.eval()
        context_len = self.context_len - 28

        # --- collapse functions ---
        dash_id = int(self.expert_cfg.dash_token_id)

        def collapse_to_allowed(x_ids: torch.Tensor, allowed_ids: torch.Tensor, dash_id: int) -> torch.Tensor:
            keep = torch.isin(x_ids, allowed_ids)
            return torch.where(keep, x_ids, torch.full_like(x_ids, dash_id))

        def collapse_to_allowed_and_dash(x_ids: torch.Tensor, allowed_ids: torch.Tensor, dash_id: int) -> torch.Tensor:
            keep = torch.isin(x_ids, allowed_ids) | (x_ids == dash_id)
            return torch.where(keep, x_ids, torch.full_like(x_ids, dash_id))

        with torch.no_grad():
            # 1) build out_tensor
            if seed is None:
                batch_size = len(prompts) if prompts is not None else 1
                seed = self.mario_lm.generate_seed(1, batch_size=batch_size).to(self.device)
                out_tensor = seed
            elif isinstance(seed, SampleOutput):
                out_tensor = seed.level_tensor.to(self.device).squeeze()
            else:
                out_tensor = seed.to(self.device).squeeze()

            if len(out_tensor.shape) < 2:
                repeat_size = len(prompts) if prompts is not None else 1
                out_tensor = out_tensor.view(1, -1).repeat(repeat_size, 1)

            # ✅ batch mismatch check: MUST be after out_tensor exists
            if prompts is not None and out_tensor.size(0) != len(prompts):
                raise ValueError(f"Batch mismatch: out_tensor batch={out_tensor.size(0)} but len(prompts)={len(prompts)}")

            # 2) Build encoder states/mask
            if encoder_hidden_states is None:
                if prompts is None:
                    raise RuntimeError("Either encoder_hidden_states or prompts must be provided.")

                def encode_from_prompt_strings(prompt_list: List[str]):
                    hs, ms = [], []
                    for p in prompt_list:
                        spec = PromptSpec.from_prompt_string(p)
                        h, m = self.mario_lm.prompter.encode_prompt_spec(spec, device=self.device)  # [5,768], [5]
                        hs.append(h)
                        ms.append(m)
                    return torch.stack(hs, dim=0), torch.stack(ms, dim=0)  # [B,5,768], [B,5]

                encoder_hidden_states, encoder_attention_mask = encode_from_prompt_strings(prompts)

            encoder_hidden_states = encoder_hidden_states.to(self.device)
            if encoder_attention_mask is not None:
                encoder_attention_mask = encoder_attention_mask.to(self.device)

            # 3) Expert gating
            if sample_mode != 0:
                if sample_mode not in self.expert_cfg.expert_cfg:
                    raise ValueError(
                        f"Unknown sample_mode={sample_mode}. Expect 0 or one of {list(self.expert_cfg.expert_cfg.keys())}"
                    )

                expert_mask_5 = self.expert_cfg.expert_cfg[sample_mode]["forced_mask_tensor"]  # [5] on device

                # gate encoder features
                encoder_hidden_states = encoder_hidden_states * expert_mask_5.view(1, 5, 1)

                # force attention mask to match expert mask
                B = encoder_hidden_states.size(0)
                encoder_attention_mask = expert_mask_5.view(1, 5).expand(B, 5).contiguous()

            # 3.5) Expert collapse + constrained sampling vocab (NEW)
            step_logits_processor = self.logits_processor
            step_logits_warper = self.logits_warper
            if sample_mode != 0:
                if sample_mode not in self.expert_cfg.expert_cfg:
                    raise ValueError(f"Unknown sample_mode={sample_mode}. Expect 0 or one of {list(self.expert_cfg.expert_cfg.keys())}")

                cfg = self.expert_cfg.expert_cfg[sample_mode]
                allowed_ids = torch.tensor(cfg["ids"], dtype=torch.long, device=self.device)

                # (A) collapse context according to collapse_mode
                if collapse_mode == 0:
                    pass
                elif collapse_mode == 1:
                    out_tensor = collapse_to_allowed(out_tensor, allowed_ids, dash_id)
                elif collapse_mode == 2:
                    out_tensor = collapse_to_allowed_and_dash(out_tensor, allowed_ids, dash_id)
                else:
                    raise ValueError(f"Unknown collapse_mode={collapse_mode}, expected 0/1/2")

                # (B) constrain generation vocab according to masked_loss_mode
                if masked_loss_mode == 0:
                    step_logits_processor = self.logits_processor
                elif masked_loss_mode == 1:
                    step_logits_processor = LogitsProcessorList(
                        [*self.logits_processor, VocabMaskProcessor(allowed_ids)]
                    )
                elif masked_loss_mode == 2:
                    allowed_plus_dash = torch.unique(
                        torch.cat([allowed_ids, torch.tensor([dash_id], device=self.device)])
                    )
                    step_logits_processor = LogitsProcessorList(
                        [*self.logits_processor, VocabMaskProcessor(allowed_plus_dash)]
                    )
                else:
                    raise ValueError(f"Unknown masked_loss_mode={masked_loss_mode}, expected 0/1/2")

                # ---- Fix 3: adjust top_k under constrained vocab ----
                if masked_loss_mode in (1, 2):
                    K = int(allowed_ids.numel())
                    if masked_loss_mode == 2:
                        has_dash = (allowed_ids == dash_id).any().item()
                        if not has_dash:
                            K += 1
                    effective_top_k = max(1, min(self.top_k, K))
                    step_logits_warper = LogitsProcessorList(
                        [
                            TopKLogitsWarper(effective_top_k),
                            TemperatureLogitsWarper(self.temperature),
                        ]
                    )
                    print("K=", K, "effective_top_k=", effective_top_k, "masked_loss_mode=", masked_loss_mode)

            
            # 4) sampling loop
            bar = np.arange(num_steps) if not self.use_tqdm else tqdm(np.arange(num_steps))
            for _ in bar:
                inp = out_tensor
                if out_tensor.shape[-1] > context_len:
                    diff = inp.shape[-1] % 14
                    ctx = context_len + diff
                    inp = inp[:, -ctx:]

                next_tokens, _ = self.step(
                    inp,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    logits_processor=step_logits_processor,
                    logits_warper=step_logits_warper,
                )

                out_tensor = torch.cat([out_tensor, next_tokens.unsqueeze(-1)], dim=-1)

            if self.use_tqdm:
                bar.close()

        sample_out = SampleOutput.from_level_predictions(
            out_tensor,
            out_tensor[:, -num_steps:],
            self.mario_lm.tokenizer,
            self.mario_lm.prompter,
        )
        self.mario_lm.train()
        return (sample_out, out_tensor) if return_tensor else sample_out

    def __call__(self, *args, **kwargs):
        return self.sample(*args, **kwargs)


class BertSampler:
    def __init__(
        self,
        mario_lm: BaseMarioLM,
        temperature: float = 2.0,
        top_k: int = 16,
        context_len: int = 448,
        mask_proportion: float = 0.16,
    ):
        self.mario_lm = mario_lm
        self.temperature = temperature
        self.top_k = top_k
        self.logits_processor = LogitsProcessorList()
        self.logits_warper = LogitsProcessorList(
            [
                TopKLogitsWarper(top_k),  # number of characters
                TemperatureLogitsWarper(temperature),
            ]
        )
        self.context_len = context_len
        self.mask_proportion = mask_proportion
        self.mask_portion = int(self.context_len * self.mask_proportion)
        self.mask_portion = self.mask_portion - self.mask_portion % 14 + 14

        self.use_argmax = False
        self.use_tqdm = False

    @property
    def device(self) -> torch.device:
        return self.mario_lm.device

    def get_context(self, input_ids, mask_indices):
        start_idx = mask_indices[0]
        end_idx = mask_indices[-1]

        if input_ids.shape[-1] <= self.context_len:
            clipped = input_ids.shape[-1] % 14
            input_ids = input_ids[:clipped]

        portion = (self.context_len - self.mask_portion) / 2

        remainder = 0
        left = start_idx - portion
        if left < 0:
            remainder = -1 * left

        right = end_idx + portion + remainder

        return input_ids[left:right]

    def sample(
        self,
        seed: Union[torch.Tensor, SampleOutput],
        mask: torch.Tensor,
        return_tensor: bool = False,
    ):
        self.mario_lm.eval()
        mask_indices = mask.nonzero()
        input_ids = seed
        if isinstance(seed, SampleOutput):
            input_ids = seed.level_tensor.to(self.device).squeeze()

        input_id_list = []
        for i in range(input_ids.shape[0]):
            input_id = input_ids[i]
            mask_index = mask_indices[mask_indices[:, 0] == i][:, -1]
            input_id = self.get_context(input_id, mask_index)
            input_id_list.append(input_id)
        #input_ids = torch.stack(input_ids, dim=0).to(self.device)
        input_ids = torch.stack(input_id_list, dim=0).to(self.device)

        attention_mask = torch.ones_like(input_ids).to(seed.device)

        if len(input_ids.shape) < 2:
            # if we pass in a single seed vector, then we repeat for each prompt
            # Otherwise, we treat inputs as separate seed-prompt pairs
            input_ids = input_ids.view(1, -1)

        out = self.mario_lm.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=None,
        )
        logits = out.logits.detach()
        if len(logits.shape) == 2:
            logits = logits.view(1, 1, -1)

        if self.use_argmax:
            tokens = logits.argmax(-1)
        else:
            tokens_scores = self.logits_processor(input_ids, tokens)
            tokens_scores = self.logits_warper(input_ids, tokens_scores)
            probs = torch.nn.functional.softmax(tokens_scores, dim=-1)
            tokens = torch.multinomial(probs, num_samples=1).squeeze(1)

        out = input_ids.detach()

        for i in range(input_ids.shape[0]):
            mask_index = mask_indices[mask_indices[:, 0] == i][:, -1]
            out[i, mask_index] = tokens[i, mask_index].detach()

        sample_out = SampleOutput.from_level_predictions(
            out,
            tokens,
            self.mario_lm.tokenizer,
            self.mario_lm.prompter,
        )
        self.mario_lm.train()
        if return_tensor:
            return sample_out, tokens
        return sample_out
