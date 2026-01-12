#!/usr/bin/env python3
"""
Demographic Parity post-processing using Fairlearn's ThresholdOptimizer.
"""

import os
import pandas as pd
import numpy as np
from fairlearn.postprocessing import ThresholdOptimizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/baseline_roberta"

VAL_CSV  = "evaluation/baseline_val_scores_with_group.csv"
TEST_CSV = "evaluation/baseline_test_scores.csv"
OUT_CSV  = "evaluation/baseline_test_scores_dp.csv"


print("[INFO] Loading baseline model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

class StoredScoreWrapper:
    def __init__(self):
        self.last_scores = None
    def fit(self, X, y):
        return self
    def predict_proba(self, X):
        scores = self.last_scores.reshape(-1, 1)
        return np.hstack([1 - scores, scores])

clf = StoredScoreWrapper()

val = pd.read_csv(VAL_CSV)
test = pd.read_csv(TEST_CSV)

for col in ["label", "score", "group"]:
    if col not in val.columns:
        raise ValueError(f"VAL missing {col}")
    if col not in test.columns:
        raise ValueError(f"TEST missing {col}")


clf.last_scores = val["score"].values

dp = ThresholdOptimizer(
    estimator=clf,
    constraints="demographic_parity",
    predict_method="predict_proba",
    prefit=True
)

dp.fit(
    X=val,
    y=val["label"],
    sensitive_features=val["group"]
)


clf.last_scores = test["score"].values
dp_pred = dp.predict(X=test, sensitive_features=test["group"])

test["dp_pred"] = dp_pred.astype(int)
test.to_csv(OUT_CSV, index=False)

print(f"[INFO] Saved DP-adjusted predictions → {OUT_CSV}")
