#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_play_paths.py

Rapid tool:
- Read MarioDataset slices
- Generate a baseline "playing path" per slice (rule-based runner)
- Attach behavior label + 1D indices + features
- Save as .pt (and optional .jsonl)

Example:
  export PYTHONPATH=$(pwd)
  python generate_play_paths.py \
    --output_pt ./model_play_paths/playing_paths.pt \
    --output_jsonl ./model_play_paths/playing_paths.jsonl

Optional:
  python generate_play_paths.py --max_samples 200
  python generate_play_paths.py --level_string ./my_level.txt
"""

import argparse
import json
import os
import sys
import math
from collections import Counter
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch

# --------------------------
# Import project package
# --------------------------
# Put repo root into sys.path so `import mg_behavior_learning` works
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    from mg_behavior_learning.dataset import MarioDataset
except Exception as e:
    print("[ERROR] Cannot import mg_behavior_learning.dataset. "
          "Make sure you run with repo root in PYTHONPATH, e.g.\n"
          "  export PYTHONPATH=$(pwd)\n"
          "  python generate_play_paths.py\n")
    raise


# --------------------------
# Behavior label names
# --------------------------
BEHAVIORS = {
    0: "FLOW_FAST",
    1: "RHYTHM_STUTTER",
    2: "PREC_HI",
    3: "PREC_LO",
    4: "JUMP_ARC_MAX",
    5: "JUMP_STREAK",
    6: "GAP_BLIND",
    7: "FAIL_30",
    8: "FAIL_50",
    9: "NORMAL",
}


# --------------------------
# Grid decoding helpers
# --------------------------
def tokens_to_grid(tokens: torch.Tensor, tokenizer, height: int = 14) -> np.ndarray:
    """
    Convert a 1D token slice into a 2D char grid [H, W].

    IMPORTANT:
    - MarioDataset string order is column-major, bottom->top within each column.
    - tokenizer.decode(tokens) returns that flattened stream.
    We reconstruct grid such that grid[y, x] uses y=0(top) .. y=H-1(bottom).
    """
    s = tokenizer.decode(tokens.detach().cpu())
    if len(s) < height:
        return np.full((height, 1), "-", dtype="<U1")

    w = len(s) // height
    s = s[: w * height]

    # column-major blocks of size H, where block is bottom->top
    cols = []
    for x in range(w):
        block = s[x * height:(x + 1) * height]  # bottom->top
        # convert to top->bottom for grid[:,x]
        col_top_to_bottom = list(block[::-1])
        cols.append(col_top_to_bottom)

    grid = np.array(cols, dtype="<U1").T  # [H, W]
    return grid


def xy_to_1d(x: int, y: int, height: int) -> int:
    """
    Map (x,y) to 1D index consistent with dataset order:
    index = x*H + (H-1-y)
    """
    return x * height + (height - 1 - y)

# --------------------------
# Path post-processing: compress to 10~25 steps
# --------------------------
def _path_event_indices(path: List[Tuple], grid: np.ndarray) -> List[int]:
    """
    Collect indices that are important to keep:
    - endpoints
    - jump/height-change events (large dy)
    - hazard cells (E) on the sampled position
    """
    if not path:
        return []
    keep = {0, len(path) - 1}
    for i in range(1, len(path)):
        # path item can be (x,y) or (x,y,t)
        x0, y0 = path[i - 1][0], path[i - 1][1]
        x1, y1 = path[i][0], path[i][1]
        if abs(y1 - y0) >= 2:
            keep.add(i - 1)
            keep.add(i)
        # hazard on point
        try:
            if is_hazard(grid[y1, x1]):
                keep.add(i)
        except Exception:
            pass
    return sorted(keep)


def compress_path_steps(
    path: List[Tuple],    
    grid: np.ndarray,
    min_steps: int = 10,
    max_steps: int = 25,
) -> List[Tuple]:
    """
    Compress a dense path into [min_steps, max_steps] points.
    Strategy:
      1) keep event points (jump/hazard/endpoints)
      2) fill the rest by uniform sampling over the original path indices
      3) if still too many, downsample uniformly (but always keep endpoints)
    """
    if not path:
        return path

    # Case A: already short enough
    if len(path) <= max_steps:
        if len(path) >= min_steps:
            return path
        # upsample by uniform picking with repetition
        out = []
        for k in range(min_steps):
            t = k / max(1, (min_steps - 1))
            idx = int(round(t * (len(path) - 1)))
            out.append(path[idx])
        return out

    # 1) event points
    ev = _path_event_indices(path, grid)
    chosen = set(ev)

    # 2) target count: at least min_steps, at most max_steps
    target = max(min_steps, min(max_steps, len(ev)))

    # If too few, add uniform indices
    if len(chosen) < target:
        need = target - len(chosen)
        for k in range(need):
            t = (k + 1) / (need + 1)
            idx = int(round(t * (len(path) - 1)))
            chosen.add(idx)

    # 3) still too few (rare): fill to min_steps
    if len(chosen) < min_steps:
        for k in range(min_steps):
            t = k / max(1, (min_steps - 1))
            idx = int(round(t * (len(path) - 1)))
            chosen.add(idx)

    idxs = sorted(chosen)
    out = [path[i] for i in idxs]

    # 4) cap to max_steps if too many (uniform downsample, keep endpoints)
    if len(out) > max_steps:
        keep = [out[0]]
        for k in range(1, max_steps - 1):
            t = k / (max_steps - 1)
            j = int(round(t * (len(out) - 1)))
            keep.append(out[j])
        keep.append(out[-1])

        # dedup (rounding collision)
        dedup = []
        for p in keep:
            if not dedup or p != dedup[-1]:
                dedup.append(p)
        out = dedup[:max_steps]

    return out

def is_solid(ch: str) -> bool:
    # You can tune this per your tile set.
    return ch in {"X", "S", "?", "Q", "B", "b", "<", ">", "[", "]"}


def is_hazard(ch: str) -> bool:
    # Treat enemies as hazards; extend if needed.
    return ch in {"E"}


def stand_y_for_column(grid: np.ndarray, x: int) -> Optional[int]:
    """
    Return a reasonable standing y (player foot position) for column x:
    find the highest solid tile from bottom, stand on the cell above it.

    If no solid exists, return None (gap).
    """
    H = grid.shape[0]
    for y in range(H - 1, -1, -1):
        if is_solid(grid[y, x]):
            stand = y - 1
            if stand < 0:
                stand = 0
            return stand
    return None

from typing import List, Tuple, Dict, Optional
import numpy as np

def generate_runner_path(grid: np.ndarray) -> Tuple[List[Tuple[int, int, str]], Dict]:
    """
    Return:
      path_with_type: list of (x, y, t) where t in {'M','J','S'}
      features: dict
    """
    H, W = grid.shape
    stand_y = [stand_y_for_column(grid, x) for x in range(W)]

    path: List[Tuple[int, int, str]] = []
    jump_count = 0
    long_jump_count = 0
    high_jump_count = 0
    max_gap_run = 0
    gap_run = 0
    height_change_count = 0
    hazards_on_path = 0

    last_y: Optional[int] = None

    x = 0
    while x < W:
        y = stand_y[x]

        # ---------- normal move ----------
        if y is not None:
            path.append((x, y, "M"))

            # hazard on the visited cell
            if is_hazard(grid[y, x]):
                hazards_on_path += 1

            if last_y is not None and abs(y - last_y) >= 2:
                height_change_count += 1
            last_y = y

            max_gap_run = max(max_gap_run, gap_run)
            gap_run = 0
            x += 1
            continue

        # ---------- gap ----------
        gap_run += 1
        max_gap_run = max(max_gap_run, gap_run)

        # find next landing
        x2 = x + 1
        while x2 < W and stand_y[x2] is None:
            x2 += 1
        if x2 >= W:
            break

        # edge case: start in gap
        if len(path) == 0:
            y2 = stand_y[x2]
            path.append((x2, y2, "M"))
            last_y = y2
            x = x2 + 1
            gap_run = 0
            continue

        # jump from last point to landing
        x1, y1, _ = path[-1]
        y2 = stand_y[x2]
        span = x2 - x1
        jump_count += 1

        # peak lift heuristic (same as your baseline)
        peak_lift = min(6, max(2, span // 2))
        peak_y = max(0, min(y1, y2) - peak_lift)

        # --- classify jump type ---
        # S: long jump => large horizontal span and low vertical requirement
        # J: high jump => peak_lift big OR big vertical delta between endpoints
        dy = abs(y2 - y1)

        if span >= 4 and peak_lift <= 3 and dy <= 2:
            jump_type = "S"
            long_jump_count += 1
        elif peak_lift >= 4 or dy >= 3:
            jump_type = "J"
            high_jump_count += 1
        else:
            jump_type = "J"
            high_jump_count += 1

        # generate arc points with jump_type
        for xi in range(x1 + 1, x2 + 1):
            t = (xi - x1) / max(1, span)
            parab = 4 * (t - 0.5) * (t - 0.5)
            yi = int(round(peak_y + parab * (max(y1, y2) - peak_y)))
            yi = max(0, min(H - 1, yi))

            path.append((xi, yi, jump_type))
            if is_hazard(grid[yi, xi]):
                hazards_on_path += 1

        last_y = y2
        x = x2 + 1
        gap_run = 0

    ys = [p[1] for p in path] if path else [H - 1]
    features = {
        "path_len": int(len(path)),
        "jump_count": int(jump_count),
        "long_jump_count": int(long_jump_count),
        "high_jump_count": int(high_jump_count),
        "max_gap_run": int(max_gap_run),
        "height_change_count": int(height_change_count),
        "hazards_on_path": int(hazards_on_path),
        "y_min": int(np.min(ys)),
        "y_max": int(np.max(ys)),
        "y_std": float(np.std(ys)),
        "span_mean": float(np.mean([abs(path[i][0]-path[i-1][0]) for i in range(1,len(path))])) if len(path)>1 else 0.0,
    }
    return path, features

def path_to_char_seq_1d(
    path_with_type: List[Tuple[int,int,str]],
    height: int = 14,
    width: int = 50,
    background: str = "-",
) -> str:
    """
    Return 1D string length = H*W (default 700), order matches MarioDataset:
      left-to-right, within each column bottom-to-top.
    """
    seq = [background] * (height * width)

    # if multiple path points hit same cell, keep the "stronger" action
    priority = {"-": 0, "M": 1, "S": 2, "J": 3}

    for (x, y, t) in path_with_type:
        if not (0 <= x < width and 0 <= y < height):
            continue
        idx = x * height + (height - 1 - y)  # (x,y)->1d
        if priority.get(t, 0) >= priority.get(seq[idx], 0):
            seq[idx] = t

    return "".join(seq)

def generate_runner_path88888(grid: np.ndarray) -> Tuple[List[Tuple[int, int, str]], Dict]:
    # ... 前段 stand_y 邏輯不變 ...
    
    path_with_type: List[Tuple[int, int, str]] = [] # 新增字元標籤：(x, y, type)

    # 在處理跳躍弧線的迴圈中：
    # span = x2 - x1
    # peak_lift = min(6, max(2, span // 2))
    
    # 判斷跳躍類型
    if span >= 4 and peak_lift <= 3:
        current_type = "S"  # 長跳
    elif peak_lift >= 4:
        current_type = "J"  # 高跳
    else:
        current_type = "J"  # 預設為一般跳躍

    # add intermediate arc points
    for xi in range(x1 + 1, x2 + 1):
        # ... t, parab, yi 計算邏輯不變 ...
        path_with_type.append((xi, yi, current_type))
        
    # 普通移動則標註為 'M'
    # path_with_type.append((x, y, "M"))
    
# --------------------------
# Baseline path generator
# --------------------------
def generate_runner_path777777(grid: np.ndarray) -> Tuple[List[Tuple[int, int]], Dict]:
    """
    Very fast baseline path:
    - Move left->right
    - Stand on top of the lowest reachable platform in each column (heuristic)
    - If there's a gap run, create a jump arc from last standable to next standable.

    Returns:
      path_xy: list[(x,y)]
      features: dict
    """
    H, W = grid.shape
    stand_y = [stand_y_for_column(grid, x) for x in range(W)]

    path: List[Tuple[int, int]] = []
    jump_count = 0
    gap_run = 0
    max_gap_run = 0
    height_changes = 0
    hazards_on_path = 0

    last_y = None

    x = 0
    while x < W:
        y = stand_y[x]
        if y is not None:
            # normal step
            path.append((x, y))
            if grid[y, x] and is_hazard(grid[y, x]):
                hazards_on_path += 1

            if last_y is not None and abs(y - last_y) >= 2:
                height_changes += 1
            last_y = y

            # reset gap run if we were in a gap
            max_gap_run = max(max_gap_run, gap_run)
            gap_run = 0
            x += 1
            continue

        # gap: find next landing
        gap_run += 1
        max_gap_run = max(max_gap_run, gap_run)

        # find next x' with standable
        x2 = x + 1
        while x2 < W and stand_y[x2] is None:
            x2 += 1

        if x2 >= W:
            # no landing within window; stop path
            break

        # jump from last point to landing
        if len(path) == 0:
            # If we start in a gap, just snap to landing (edge case)
            path.append((x2, stand_y[x2]))
            last_y = stand_y[x2]
            x = x2 + 1
            gap_run = 0
            continue

        x1, y1 = path[-1]
        y2 = stand_y[x2]
        jump_count += 1

        # Create a simple arc over the gap: peak is higher for longer gaps
        span = x2 - x1
        peak_lift = min(6, max(2, span // 2))  # tune
        peak_y = max(0, min(y1, y2) - peak_lift)

        # add intermediate arc points
        for xi in range(x1 + 1, x2 + 1):
            t = (xi - x1) / max(1, span)
            # parabola between endpoints with peak at t=0.5
            parab = 4 * (t - 0.5) * (t - 0.5)  # 0 at 0.5, 1 at ends
            yi = int(round(peak_y + parab * (max(y1, y2) - peak_y)))
            yi = max(0, min(H - 1, yi))
            path.append((xi, yi))
            if is_hazard(grid[yi, xi]):
                hazards_on_path += 1

        last_y = y2
        x = x2 + 1
        gap_run = 0

    # simple features
    ys = [p[1] for p in path] if path else [H - 1]
    features = {
        "path_len": int(len(path)),
        "jump_count": int(jump_count),
        "max_gap_run": int(max_gap_run),
        "height_change_count": int(height_changes),
        "hazards_on_path": int(hazards_on_path),
        "y_min": int(np.min(ys)),
        "y_max": int(np.max(ys)),
        "y_std": float(np.std(ys)),
    }
    return path, features


# --------------------------
# Path-based behavior labeling (Phase 1 heuristic)
# --------------------------
def assign_behavior_from_features(feat: Dict) -> int:
    """
    Single-label behavior id (0..9).
    This is *path-centric* (not full grid-centric).
    Tune thresholds as you like.
    """
    jump = feat["jump_count"]
    max_gap = feat["max_gap_run"]
    hchg = feat["height_change_count"]
    haz = feat["hazards_on_path"]

    # Blind/large gaps
    if max_gap >= 6:
        return 6  # GAP_BLIND
    if max_gap >= 4:
        return 4  # JUMP_ARC_MAX

    # Jump streak (many jumps)
    if jump >= 4:
        return 5  # JUMP_STREAK

    # Fail proxies: hazards + terrain changes
    if haz >= 4 and hchg >= 4:
        return 8  # FAIL_50
    if haz >= 3 and hchg >= 3:
        return 7  # FAIL_30

    # Precision proxies: lots of height changes suggests tight steps
    if hchg >= 5:
        return 2  # PREC_HI
    if hchg <= 1 and jump <= 1 and haz <= 1:
        return 0  # FLOW_FAST

    if haz >= 2 or hchg >= 3:
        return 1  # RHYTHM_STUTTER

    return 9  # NORMAL


# --------------------------
# Main
# --------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_pt", type=str, default="./model_play_paths/playing_paths.pt")
    ap.add_argument("--output_jsonl", type=str, default="./model_play_paths/playing_paths.jsonl")
    ap.add_argument("--level_string", type=str, default=None, help="Optional: .txt path or raw level string")
    ap.add_argument("--context_len", type=int, default=700)
    ap.add_argument("--height", type=int, default=14)
    ap.add_argument("--sample_all_indices", action="store_true")
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--no_jsonl", action="store_true", help="Disable jsonl output")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output_pt) or ".", exist_ok=True)
    if not args.no_jsonl:
        os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)

    # Build dataset (no behavior_labels_path here; we are generating play-path + labels)
    dataset = MarioDataset(
        tokenizer=None,
        level_string=args.level_string,
        context_len=args.context_len,
        height=args.height,
        remove_start_end_tokens=False,
        sample_all_indices=args.sample_all_indices,
        behavior_labels_path=None,
    )

    n = len(dataset)
    if args.max_samples is not None:
        n = min(n, int(args.max_samples))

    print(f"[play_paths] dataset length = {len(dataset)} (using n={n})")

    records: List[Dict] = []
    dist = Counter()

    jsonl_f = None
    if not args.no_jsonl:
        jsonl_f = open(args.output_jsonl, "w", encoding="utf-8")

    for i in range(n):
        item = dataset[i]
        tokens = item[0]  # [context_len]
        grid = tokens_to_grid(tokens, dataset.tokenizer, height=args.height)

        path_xy_t, feat = generate_runner_path(grid)

        # compress (still keeps (x,y,t))
        path_xy_t = compress_path_steps(path_xy_t, grid, min_steps=10, max_steps=25)
        feat["path_len_compressed"] = int(len(path_xy_t))

        path_1d = [xy_to_1d(x, y, args.height) for (x, y, _t) in path_xy_t]
        path_char_seq = path_to_char_seq_1d(path_xy_t, height=args.height, width=50)

        rec = {
            "slice_id": int(i),
            "path_xy_t": [(int(x), int(y), str(t)) for (x, y, t) in path_xy_t],
            "path_1d": [int(v) for v in path_1d],
            "path_char_seq": path_char_seq,  # len=700
            "features": feat,
        }
        records.append(rec)

        if jsonl_f is not None:
            # JSON can't store tuples; convert path_xy to list lists for readability
            rec_json = dict(rec)
            rec_json["path_xy_t"] = [[x, y, t] for (x, y, t) in rec["path_xy_t"]]
            jsonl_f.write(json.dumps(rec_json, ensure_ascii=False) + "\n")

        if (i + 1) % 500 == 0:
            print(f"[play_paths] {i+1}/{n} done...")

    if jsonl_f is not None:
        jsonl_f.close()

    print("[play_paths] label distribution:")
    for k in sorted(BEHAVIORS.keys()):
        print(f"  {k:2d} {BEHAVIORS[k]:14s} : {dist.get(k, 0)}")

    print(f"[play_paths] saving .pt to: {args.output_pt}")
    torch.save(records, args.output_pt)

    print("[play_paths] done.")
    print("  records:", len(records))
    if records:
        print("  example keys:", list(records[0].keys()))


if __name__ == "__main__":
    main()


"""
==============================
00:00:00] Pre-processing sequences                 ████████████████████████████ 0        /        0
[00:00:00] Tokenize words                           ████████████████████████████ 15       /       15
[00:00:00] Count pairs                              ████████████████████████████ 15       /       15
[00:00:00] Compute merges                           ████████████████████████████ 0        /        0

Token indices sequence length is longer than the specified maximum sequence length for this model (102116 > 1024). Running this sequence through the model will result in indexing errors
[play_paths] dataset length = 7244 (using n=7244)
[play_paths] 500/7244 done...
[play_paths] 7000/7244 done...
[play_paths] label distribution:
   0 FLOW_FAST      : 1271
   1 RHYTHM_STUTTER : 1131
   2 PREC_HI        : 520
   3 PREC_LO        : 0
   4 JUMP_ARC_MAX   : 0
   5 JUMP_STREAK    : 2459
   6 GAP_BLIND      : 0
   7 FAIL_30        : 83
   8 FAIL_50        : 26
   9 NORMAL         : 1754
[play_paths] saving .pt to: ./model_play_paths/playing_paths.pt
[play_paths] done.
  records: 7244
  example keys: ['slice_id', 'behavior_id', 'behavior_name', 'path_xy', 'path_1d', 'features']
"""