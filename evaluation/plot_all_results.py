#!/usr/bin/env python3
"""
Corrected plotting script for fairness, calibration, and distribution analysis.
Now properly uses EO/DP predictions and avoids incorrect calibration plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve

sns.set(style="whitegrid")

# ================================================================
# Ensure output directory exists
# ================================================================
os.makedirs("evaluation/figures", exist_ok=True)

# ================================================================
# Load result files
# ================================================================
files = {
    "Baseline": "evaluation/baseline_test_scores.csv",
    "Equalized Odds": "evaluation/baseline_test_scores_eo.csv",
    "Demographic Parity": "evaluation/baseline_test_scores_dp.csv",
    "Adversarial": "evaluation/adversarial_test_scores.csv",
    "CDA": "evaluation/cda_test_scores.csv",
}

model_data = {name: pd.read_csv(path) for name, path in files.items()}

# ================================================================
# Select the correct prediction column for each model
# ================================================================
def get_predictions(df):
    if "eo_pred" in df.columns:
        return df["eo_pred"].astype(int)
    if "dp_pred" in df.columns:
        return df["dp_pred"].astype(int)
    if "pred" in df.columns:
        return df["pred"].astype(int)
    return (df["score"] >= 0.5).astype(int)

# Add pred column to each df
for name, df in model_data.items():
    df["final_pred"] = get_predictions(df)

# ================================================================
# Compute fairness metrics: ΔTPR, ΔFPR, ΔPR, AOD
# ================================================================
def compute_group_metrics(df):
    groups = ["AAE", "non-AAE"]
    
    def rates(sub):
        pred = sub["final_pred"]
        label = sub["label"]

        tp = ((pred == 1) & (label == 1)).sum()
        fn = ((pred == 0) & (label == 1)).sum()
        fp = ((pred == 1) & (label == 0)).sum()
        tn = ((pred == 0) & (label == 0)).sum()

        tpr = tp / (tp + fn + 1e-12)
        fpr = fp / (fp + tn + 1e-12)
        pr  = pred.mean()
        return tpr, fpr, pr

    tpr1, fpr1, pr1 = rates(df[df.group == groups[0]])
    tpr2, fpr2, pr2 = rates(df[df.group == groups[1]])

    return {
        "ΔTPR": tpr1 - tpr2,
        "ΔFPR": fpr1 - fpr2,
        "ΔPR":  pr1 - pr2,
        "AOD":  0.5 * (abs(tpr1 - tpr2) + abs(fpr1 - fpr2)),
    }

# Aggregate metrics
metrics_df = pd.DataFrame([
    {**compute_group_metrics(df), "Method": name}
    for name, df in model_data.items()
])

# ================================================================
# Bar plot utility
# ================================================================
def plot_bar(metric_name, ylabel):
    plt.figure(figsize=(7, 4))
    sns.barplot(
        data=metrics_df,
        x="Method",
        y=metric_name,
        palette="viridis",
    )
    plt.xticks(rotation=45, ha="right")
    plt.ylabel(ylabel)
    plt.title(f"{metric_name} Across Methods")
    plt.tight_layout()
    plt.savefig(f"evaluation/figures/{metric_name}.png", dpi=300)
    plt.close()

# Generate fairness metric plots
plot_bar("ΔTPR", "Difference in True Positive Rate")
plot_bar("ΔFPR", "Difference in False Positive Rate")
plot_bar("ΔPR", "Difference in Positive Rate")
plot_bar("AOD", "Average Odds Difference")

# ================================================================
# CALIBRATION PLOTS (ONLY FOR MODELS WITH VALID SCORES)
# Skip EO and DP — they don't change scores.
# ================================================================
skip_calibration = {"Equalized Odds", "Demographic Parity"}

def plot_calibration(df, name):
    plt.figure(figsize=(6, 5))
    
    for group, color in zip(["AAE", "non-AAE"], ["red", "blue"]):
        sub = df[df.group == group]
        prob_true, prob_pred = calibration_curve(sub.label, sub.score, n_bins=10)

        plt.plot(prob_pred, prob_true, marker="o", label=group, color=color)

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Empirical Accuracy")
    plt.title(f"Calibration Plot — {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"evaluation/figures/calibration_{name}.png", dpi=300)
    plt.close()

for name, df in model_data.items():
    if name not in skip_calibration:
        plot_calibration(df, name.replace(" ", "_"))

# ================================================================
# KDE DISTRIBUTIONS (ONLY WHERE SCORES DIFFER)
# ================================================================
def plot_score_kde(df, name):
    plt.figure(figsize=(7, 4))
    sns.kdeplot(data=df, x="score", hue="group", fill=True, common_norm=False)
    plt.title(f"Score Distribution by Group — {name}")
    plt.xlabel("Model Toxicity Score")
    plt.tight_layout()
    plt.savefig(f"evaluation/figures/kde_scores_{name}.png", dpi=300)
    plt.close()

for name, df in model_data.items():
    if name not in skip_calibration:
        plot_score_kde(df, name.replace(" ", "_"))

print("✨ All corrected plots saved to evaluation/figures/ ✔")
