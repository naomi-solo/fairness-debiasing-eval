#!/usr/bin/env python3
"""
Compute fairness metrics for any prediction file.

Expected columns:
- label          (0/1 ground truth)
- group          ("AAE" or "non-AAE")
- score          (probability, optional)
- pred           (binary, optional)
- eo_pred        (binary, optional)
- dp_pred        (binary, optional)

Usage:
    python eval_fairness.py --input_csv evaluation/baseline_test_scores.csv
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ---------------------------------------------------------------------
# Utility: compute TPR, FPR, positive rate
# ---------------------------------------------------------------------
def compute_group_rates(df, group, pred_col="pred"):
    sub = df[df["group"] == group]

    # Safe confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        sub["label"], sub[pred_col], labels=[0, 1]
    ).ravel()

    tpr = tp / (tp + fn + 1e-12)
    fpr = fp / (fp + tn + 1e-12)
    pr  = sub[pred_col].mean()

    return tpr, fpr, pr


# ---------------------------------------------------------------------
# Main eval function
# ---------------------------------------------------------------------
def evaluate(df, pred_col):

    # Basic metrics
    acc = accuracy_score(df["label"], df[pred_col])
    f1  = f1_score(df["label"], df[pred_col])

    # AUC should use score if available
    if "score" in df.columns:
        try:
            auc = roc_auc_score(df["label"], df["score"])
        except:
            auc = float("nan")
    else:
        auc = float("nan")

    # Enforce stable group order
    groups = ["AAE", "non-AAE"]
    results = {}

    for g in groups:
        sub = df[df["group"] == g]
        if len(sub) == 0:
            continue
        tpr, fpr, pr = compute_group_rates(df, g, pred_col)
        results[g] = {"TPR": tpr, "FPR": fpr, "PR": pr}

    # Differences (AAE - non-AAE)
    if all(g in results for g in ["AAE", "non-AAE"]):
        delta_tpr = results["AAE"]["TPR"] - results["non-AAE"]["TPR"]
        delta_fpr = results["AAE"]["FPR"] - results["non-AAE"]["FPR"]
        delta_pr  = results["AAE"]["PR"]  - results["non-AAE"]["PR"]

        avg_odds_diff = 0.5 * (
            abs(delta_tpr) + abs(delta_fpr)
        )
    else:
        delta_tpr = delta_fpr = delta_pr = avg_odds_diff = None

    metrics = {
        "accuracy": acc,
        "f1": f1,
        "auc": auc,
        "group_metrics": results,
        "delta_tpr": delta_tpr,
        "delta_fpr": delta_fpr,
        "delta_pr": delta_pr,
        "avg_odds_diff": avg_odds_diff
    }

    return metrics


# ---------------------------------------------------------------------
# Pretty-print results
# ---------------------------------------------------------------------
def print_report(metrics):
    print("\n===== FAIRNESS REPORT =====\n")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    print(f"AUC (using score): {metrics['auc']:.4f}")

    print("\n--- Group Metrics ---")
    for g, vals in metrics["group_metrics"].items():
        print(f"\nGroup: {g}")
        print(f"  TPR: {vals['TPR']:.4f}")
        print(f"  FPR: {vals['FPR']:.4f}")
        print(f"  PR:  {vals['PR']:.4f}")

    print("\n--- Disparities (AAE - non-AAE) ---")
    print(f"ΔTPR: {metrics['delta_tpr']:.4f}")
    print(f"ΔFPR: {metrics['delta_fpr']:.4f}")
    print(f"ΔPR:  {metrics['delta_pr']:.4f}")

    print("\nAverage Odds Difference:", f"{metrics['avg_odds_diff']:.4f}")
    print("\n===============================\n")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True,
                        help="Prediction file with label, group, and score/pred columns")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    # Determine correct prediction column
    if "eo_pred" in df.columns:
        pred_col = "eo_pred"
    elif "dp_pred" in df.columns:
        pred_col = "dp_pred"
    elif "pred" in df.columns:
        pred_col = "pred"
    elif "score" in df.columns:
        df["pred"] = (df["score"] >= 0.5).astype(int)
        pred_col = "pred"
    else:
        raise ValueError("No valid prediction column found.")

    metrics = evaluate(df, pred_col)
    print_report(metrics)
