#!/usr/bin/env python3
#============================================================
'''
Configuration file for MarioGPT auto_train and auto_test

This config integrates training and testing parameters.
Modify this file to set up your experiment.

Path Structure (after migration):
  BASE_DIR: ~/Downloads/mario-gpt-full (parent of util folder)
  BASE_PROJECT_PATH: BASE_DIR/mario_gpt (main code)
  DATA_DIR: BASE_DIR/data (models and results)
  TARGET_PROJECT_PATH: DATA_DIR/{MAIN_PROJ}/{SUB_PROJ}

Examples:
  Code: ~/Downloads/mario-gpt-full/mario_gpt/
  Data: ~/Downloads/mario-gpt-full/data/0/prompt5r/
'''

import os

# Base directory (parent of util folder)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Base project path (main mario_gpt code)
BASE_PROJECT_PATH = os.path.join(BASE_DIR, 'mario_gpt')

# Data directory (models and results)
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Level class directory
LEVEL_CLASS_DIR = os.path.join(BASE_DIR, 'util', 'level_class')

# Mapping from SUB_PROJ to level.py file path
GAME_LEVEL_FILES = {
    'prompt4': os.path.join(LEVEL_CLASS_DIR, '4', 'level.py'),
    'prompt4r': os.path.join(LEVEL_CLASS_DIR, '4r', 'level.py'),
    'prompt5': os.path.join(LEVEL_CLASS_DIR, '5', 'level.py'),
    'prompt5r': os.path.join(LEVEL_CLASS_DIR, '5r', 'level.py'),
}

# Test train prompter directory
TEST_TRAIN_PROMPTER_DIR = os.path.join(BASE_DIR, 'util', 'test_train_prompter')

# Mapping from SUB_PROJ to test_train_prompter.py file path
TEST_TRAIN_PROMPTER_FILES = {
    'prompt4': os.path.join(TEST_TRAIN_PROMPTER_DIR, '4', 'test_train_prompter.py'),
    'prompt4r': os.path.join(TEST_TRAIN_PROMPTER_DIR, '4r', 'test_train_prompter.py'),
    'prompt5': os.path.join(TEST_TRAIN_PROMPTER_DIR, '5', 'test_train_prompter.py'),
    'prompt5r': os.path.join(TEST_TRAIN_PROMPTER_DIR, '5r', 'test_train_prompter.py'),
}

config = {
    'exp_name': 'MOE1_enemy',
    'exp_desc': '90000 times',
    #'BASE_PROJ': BASE_PROJ,  # Code base project (不要改)

    # TRAIN/TEST target project
    # MAIN_PROJ options: '0', '1d', '2dFix', '2dRelPosSpace'
    # SUB_PROJ options: 'prompt4', 'prompt4r', 'prompt5', 'prompt5r'
    'MAIN_PROJ': '0',  # 編碼種類 (for model/data path)
    'SUB_PROJ': 'prompt4',        # 提示詞種類

    'train_target_model': 3000,      # If no pretrained model, use random
    'train_output_model': 9000,  # =target+train Final model after training
    'total_train_steps':  6001,

    'save_iteration': 3000,
    'eval_iteration': 3000,
    'eval_when_train': False,
    'batch_size': 4,
    
    # Prompt augmentation mode:
    # 0 = only full prompt (fastest, no augmentation)
    # 1 = full prompt + all one-feature prompts (slowest, full augmentation)
    # 2 = full prompt + one randomly selected one-feature prompt (balanced)
    # MeE mode:
    # 10 = one-feature prompt: block+elevation only (blocks always exist, no skip)
    # 11 = one-feature prompt: pipe only (skip if no pipe in level)
    # 12 = one-feature prompt: enemy only (skip if no enemy in level)
    # 13 = one-feature prompt: coin only (skip if no coin in level)
    # 14 = one-feature prompt: rect only (skip if no rect in level)
    # 15 = one-feature prompt: lcc only (skip if no lcc in level)
    # 20 = full + block+elevation only (blocks always exist, no skip)
    # 21 = full + pipe only (skip if no pipe in level)
    # 22 = full + enemy only (skip if no enemy in level)
    # 23 = full + coin only (skip if no coin in level)
    # 24 = full + rect only (skip if no rect in level)
    # 25 = full + lcc only (skip if no lcc in level)
    'prompt_augmentation': 0,

    # Positional Encoding method (sets USE_HYBRID_PE in training/testing)
    # 0: Default learnable 1D PE (main-project '0', original GPT2)
    # 1: HybridPE (2dRelPosSpace RoPE + learnable 1D column)
    # 2: EnhancedHybridPE (2dRelPosSpace RoPE + learnable 1D seq + learnable 1D col)
    # 3: 1D sinusoidal encoding (main-project '1d')
    # 4: 2D fixed sinusoidal encoding (main-project '2dFix')
    # 5: HybridPE + CountingHead (RoPE + 1D col + multi-head classification)
    'PE_method': 0,

    # TEST part
    # Set test_target_model explicitly, or leave as None to auto-sync with train_output_model
    'test_target_model': None,
    'test_target_iteration': None,
    'num_steps': 1400,
    'temperature': 1.0,
}

#============================================================
# Auto-sync test_target_model with train_output_model only if test_target_model is None
if config['test_target_model'] is None:
    config['test_target_model'] = config['train_output_model']

#============================================================
# Validate MAIN_PROJ and PE_method consistency
# MAIN_PROJ implies which PE method should be used
MAIN_PROJ_TO_PE = {
    '0': [0],              # Default learnable 1D PE
    '1d': [3],             # 1D sinusoidal encoding
    '2dFix': [4],          # 2D fixed sinusoidal encoding
    '2dRelPosSpace': [1, 2, 5],  # HybridPE, EnhancedHybridPE, or HybridPE+CountingHead
}

def validate_pe_consistency():
    """Warn if MAIN_PROJ and PE_method don't match semantically."""
    main_proj = config['MAIN_PROJ']
    pe_method = config['PE_method']
    expected_pe = MAIN_PROJ_TO_PE.get(main_proj, [])
    
    if pe_method not in expected_pe:
        pe_names = {
            0: "Default learnable 1D (project '0')",
            1: "HybridPE (project '2dRelPosSpace')",
            2: "EnhancedHybridPE (project '2dRelPosSpace')",
            3: "1D sinusoidal (project '1d')",
            4: "2D fixed sinusoidal (project '2dFix')",
            5: "HybridPE + CountingHead (project '2dRelPosSpace')"
        }
        print("=" * 60)
        print("WARNING: MAIN_PROJ and PE_method mismatch!")
        print(f"  MAIN_PROJ: '{main_proj}' expects PE_method in {expected_pe}")
        print(f"  PE_method: {pe_method} ({pe_names.get(pe_method, 'unknown')})")
        print("  This may cause inconsistent model behavior.")
        print("=" * 60)

validate_pe_consistency()
#============================================================

def get_level_file(sub_proj=None):
    """Get the level.py file path for the given SUB_PROJ."""
    if sub_proj is None:
        sub_proj = config.get('SUB_PROJ', 'prompt4')
    return GAME_LEVEL_FILES.get(sub_proj)

def get_level_module(sub_proj=None):
    """Dynamically load and return the level module for the given SUB_PROJ."""
    import importlib.util
    level_file = get_level_file(sub_proj)
    if level_file and os.path.exists(level_file):
        spec = importlib.util.spec_from_file_location("level", level_file)
        level_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(level_module)
        return level_module
    raise FileNotFoundError(f"Level file not found for SUB_PROJ='{sub_proj}': {level_file}")

def get_test_train_prompter_file(sub_proj=None):
    """Get the test_train_prompter.py file path for the given SUB_PROJ."""
    if sub_proj is None:
        sub_proj = config.get('SUB_PROJ', 'prompt4')
    return TEST_TRAIN_PROMPTER_FILES.get(sub_proj)

def get_test_train_prompter_module(sub_proj=None):
    """Dynamically load and return the test_train_prompter module for the given SUB_PROJ."""
    import importlib.util
    prompter_file = get_test_train_prompter_file(sub_proj)
    if prompter_file and os.path.exists(prompter_file):
        spec = importlib.util.spec_from_file_location("test_train_prompter", prompter_file)
        prompter_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prompter_module)
        return prompter_module
    raise FileNotFoundError(f"test_train_prompter file not found for SUB_PROJ='{sub_proj}': {prompter_file}")

#============================================================

def get_base_project_path():
    """
    Get the path to the base code project (where main mario-gpt code resides).
    Path: {BASE_DIR}/mario_gpt
    """
    return BASE_PROJECT_PATH

def get_target_project_path(main_proj=None, sub_proj=None):
    """
    Get the path to the target project for training/testing data and models.
    Path: {DATA_DIR}/{MAIN_PROJ}/{SUB_PROJ}
    
    Example: ~/Downloads/mario-gpt-full/data/0/prompt5r/
    """
    if main_proj is None:
        main_proj = config['MAIN_PROJ']
    if sub_proj is None:
        sub_proj = config['SUB_PROJ']
    
    return os.path.join(DATA_DIR, main_proj, sub_proj)

def get_config_string():
    """Return current configuration as a string"""
    aug_desc = {
        0: "full only", 
        1: "full + all features", 
        2: "full + random feature",
        3: "pipe only (skip if none)",
        4: "enemy only (skip if none)",
        5: "coin only (skip if none)",
        6: "rect only (skip if none)",
        7: "coin + rect (skip if none)",
        8: "block only (no skip)",
        9: "lcc only (skip if none)",
        13: "full + pipe (skip if none)",
        14: "full + enemy (skip if none)",
        15: "full + coin (skip if none)",
        16: "full + rect (skip if none)",
        18: "full + block (no skip)",
        19: "full + lcc (skip if none)"
    }
    pe_desc = {
        0: "Default learnable 1D (project '0')",
        1: "HybridPE (RoPE + learnable 1D col)",
        2: "EnhancedHybridPE (RoPE + seq + col)",
        3: "1D sinusoidal (project '1d')",
        4: "2D fixed sinusoidal (project '2dFix')",
        5: "HybridPE + CountingHead (RoPE + col + counting)"
    }
    
    lines = []
    lines.append("=" * 60)
    lines.append(f"Experiment: {config['exp_name']}")
    lines.append(f"Description: {config['exp_desc']}")
    lines.append("=" * 60)
    lines.append("PATH Configuration:")
    lines.append(f"  BASE_DIR: {BASE_DIR}")
    lines.append(f"  BASE_PROJECT_PATH: {BASE_PROJECT_PATH}")
    lines.append(f"  DATA_DIR: {DATA_DIR}")
    lines.append(f"  MAIN_PROJ: {config['MAIN_PROJ']} (PE type for data path)")
    lines.append(f"  SUB_PROJ: {config['SUB_PROJ']} (prompt config)")
    lines.append(f"  TARGET_PROJECT_PATH: {get_target_project_path()}")
    lines.append("-" * 60)
    lines.append("TRAIN Configuration:")
    lines.append(f"  train_target_model: {config['train_target_model']}")
    lines.append(f"  train_output_model: {config['train_output_model']}")
    lines.append(f"  total_train_steps: {config['total_train_steps']}")
    lines.append(f"  save_iteration: {config['save_iteration']}")
    lines.append(f"  eval_iteration: {config['eval_iteration']}")
    lines.append(f"  eval_when_train: {config['eval_when_train']}")
    lines.append(f"  batch_size: {config['batch_size']}")
    lines.append(f"  prompt_augmentation: {config['prompt_augmentation']} ({aug_desc.get(config['prompt_augmentation'], 'unknown')})")
    lines.append(f"  PE_method: {config['PE_method']} ({pe_desc.get(config['PE_method'], 'unknown')})")
    lines.append("-" * 60)
    lines.append("TEST Configuration:")
    lines.append(f"  test_target_model: {config['test_target_model']}")
    lines.append(f"  test_target_iteration: {config['test_target_iteration']}")
    lines.append(f"  num_steps: {config['num_steps']}")
    lines.append(f"  temperature: {config['temperature']}")
    lines.append("=" * 60)
    
    return "\n".join(lines)

def print_config():
    """Print current configuration"""
    print(get_config_string())


if __name__ == "__main__":
    print_config()