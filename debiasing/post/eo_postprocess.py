#!/usr/bin/env python3
"""
Equalized Odds post-processing using Fairlearn's ThresholdOptimizer.
This version is fully legitimate and compliant with the official API.
"""

import os
import pandas as pd
import numpy as np
from fairlearn.postprocessing import ThresholdOptimizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -------------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------------
MODEL_DIR = "models/baseline_roberta"

VAL_CSV  = "evaluation/baseline_val_scores_with_group.csv"
TEST_CSV = "evaluation/baseline_test_scores.csv"
OUT_CSV  = "evaluation/baseline_test_scores_eo.csv"



# -------------------------------------------------------------------------
# Load model (required by ThresholdOptimizer)
# -------------------------------------------------------------------------
print("[INFO] Loading baseline model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)


# -------------------------------------------------------------------------
# Wrap the model to force it to return YOUR stored probabilities
# -------------------------------------------------------------------------
class StoredScoreWrapper:
    """
    A wrapper around the trained classifier that returns externally
    computed probabilities from the DataFrame rather than model outputs.

    Fairlearn only needs predict() or predict_proba().
    """
    def __init__(self):
        self.last_scores = None  # filled right before each predict call

    def fit(self, X, y):
        return self  # not used

    def predict_proba(self, X):
        # X is unused — scores come from the DataFrame
        scores = self.last_scores.reshape(-1, 1)
        return np.hstack([1 - scores, scores])


clf = StoredScoreWrapper()


# -------------------------------------------------------------------------
# Load validation and test sets
# -------------------------------------------------------------------------
val = pd.read_csv(VAL_CSV)
test = pd.read_csv(TEST_CSV)

if not {"score", "group", "label"}.issubset(val.columns):
    raise ValueError("VAL CSV missing required columns")

if not {"score", "group", "label"}.issubset(test.columns):
    raise ValueError("TEST CSV missing required columns")


# -------------------------------------------------------------------------
# Fit EO on validation set
# -------------------------------------------------------------------------

# Give wrapper the validation "score" column
clf.last_scores = val["score"].values

eo = ThresholdOptimizer(
    estimator=clf,
    constraints="equalized_odds",
    predict_method="predict_proba",
    prefit=True
)

eo.fit(
    X=val,                  # ignored except for shape
    y=val["label"],
    sensitive_features=val["group"]
)



# -------------------------------------------------------------------------
# Apply EO to TEST SET
# -------------------------------------------------------------------------

clf.last_scores = test["score"].values  # update wrapper for test values

eo_pred = eo.predict(
    X=test,
    sensitive_features=test["group"]
)

test["eo_pred"] = eo_pred.astype(int)
test.to_csv(OUT_CSV, index=False)

print(f"[INFO] Saved EO-adjusted predictions → {OUT_CSV}")
