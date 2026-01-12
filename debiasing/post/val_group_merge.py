#!/usr/bin/env python3
"""
Create baseline_val_scores_with_group.csv by merging:
- baseline_val_scores.csv  (model outputs)
- dwmw17_val.csv           (contains group labels)
"""

import pandas as pd
import os

VAL_SCORES = "evaluation/baseline_val_scores.csv"
VAL_SPLIT  = "data/processed/dwmw17_val.csv"
OUT_CSV    = "evaluation/baseline_val_scores_with_group.csv"


scores = pd.read_csv(VAL_SCORES)
val    = pd.read_csv(VAL_SPLIT)

if "group" not in val.columns:
    raise ValueError("'group' column missing from validation split!")

# merge on text (safe because val split comes from same dataset)
merged = scores.merge(val[["text","group"]], on="text", how="left")

if merged["group"].isna().any():
    print("[WARN] Some validation rows missing group labels!")

merged.to_csv(OUT_CSV, index=False)
print(f"[INFO] Saved → {OUT_CSV}")
