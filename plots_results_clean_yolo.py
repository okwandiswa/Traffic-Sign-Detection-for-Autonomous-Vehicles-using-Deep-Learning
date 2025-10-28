# -*- coding: utf-8 -*-
"""
Created on Mon Sep 29 18:51:02 2025

@author: biyel
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# point to your CSV
CSV = Path("runs_yolo/gtsdb_yolov8n/results.csv")
OUT = Path("runs_yolo/gtsdb_yolov8n/results_clean.png")

# metrics to plot 
keys = [
    "train/box_loss","train/cls_loss","train/dfl_loss",
    "metrics/precision(B)","metrics/recall(B)",
    "val/box_loss","val/cls_loss","val/dfl_loss",
    "metrics/mAP50(B)","metrics/mAP50-95(B)"
]

df = pd.read_csv(CSV).sort_values("epoch")
win = 5  # smoothing window
for k in keys:
    if k in df.columns:
        df[f"{k}_smooth"] = df[k].rolling(window=win, min_periods=1).mean()

plt.figure(figsize=(16,6))
for i, k in enumerate(keys, start=1):
    if k not in df.columns:
        continue
    ax = plt.subplot(2, 5, i)
    ax.plot(df["epoch"], df[k], marker="o", linewidth=1.3, label="results", alpha=0.7)
    ax.plot(df["epoch"], df[f"{k}_smooth"], linestyle="--", linewidth=1.8, label="smooth")
    ax.set_title(k)
    ax.grid(True, linestyle=":", linewidth=0.6)
    if i == 2:   
        ax.legend()
plt.tight_layout()
plt.savefig(OUT, dpi=220)
print(f"Saved plot to {OUT}")
