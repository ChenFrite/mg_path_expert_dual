#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import numpy as np
import torch
from tqdm import tqdm

# 確保引用路徑
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mg_behavior_learning.dataset import MarioDataset
# 假設您的 path tool 邏輯已封裝在 generate_play_paths.py
from path_tool import generate_runner_path, tokens_to_grid

def export_parallel_levels(output_dir="./parallel_data"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 載入原始數據集 (讀取大圖)
    print("Loading dataset...")
    dataset = MarioDataset(level_string=None, context_len=700)
    
    # 2. 計算全局維度
    height = 14
    total_tokens = len(dataset.input_ids)
    total_width = total_tokens // height
    
    # 3. 初始化全局矩陣
    # Tiles: 存放原始瓦片
    # Paths: 存放行為字元 (M, J, S, -)
    full_tile_grid = np.full((height, total_width), "-", dtype="<U1")
    full_path_grid = np.full((height, total_width), "-", dtype="<U1")
    
    # 動作優先權：J > S > M > -
    priority = {"-": 0, "M": 1, "S": 2, "J": 3}

    print(f"Exporting {total_width} columns to parallel levels...")

    # 4. 遍歷所有切片進行填充
    # 我們使用 dataset.indices 來確定每個 Slice 在大圖中的精確位置
    for i in tqdm(range(len(dataset))):
        # 取得該 Slice 的地圖 Token 與座標偏移
        tokens = dataset[i][0]
        start_token_idx = dataset.indices[i][0]
        start_x = start_token_idx // height
        
        # A. 填充地圖瓦片 (重建 2D Grid)
        grid_tiles = tokens_to_grid(tokens, dataset.tokenizer, height=height)
        w_slice = grid_tiles.shape[1]
        
        # B. 生成行為路徑 (利用您的 Path Tool)
        grid_paths_data, _ = generate_runner_path(grid_tiles)
        
        # 將 Slice 寫入全局大圖
        # 處理 Tiles
        full_tile_grid[:, start_x : start_x + w_slice] = grid_tiles
        
        # 處理 Paths (考慮動作優先權)
        for (xi, yi, t) in grid_paths_data:
            gx = start_x + xi
            if gx < total_width:
                prev_t = full_path_grid[yi, gx]
                if priority.get(t, 0) >= priority.get(prev_t, 0):
                    full_path_grid[yi, gx] = t

    # 5. 輸出為 .txt 文件
    # 格式：Row-by-row (14 行)，每行長度為 total_width
    tile_path = os.path.join(output_dir, "level_tiles.txt")
    path_path = os.path.join(output_dir, "level_paths.txt")

    with open(tile_path, "w") as f_tile, open(path_path, "w") as f_path:
        for y in range(height):
            f_tile.write("".join(full_tile_grid[y, :]) + "\n")
            f_path.write("".join(full_path_grid[y, :]) + "\n")

    print(f"\nSuccess!")
    print(f"Tiles level saved to: {tile_path}")
    print(f"Paths level saved to: {path_path}")

if __name__ == "__main__":
    export_parallel_levels()
