#!/usr/bin/env python3
"""
Generate baseline model predictions on the TEST split.

Reads:
- data/processed/dwmw17_test.csv (text, toxicity, group)

Outputs:
- evaluation/baseline_test_scores.csv with columns:
    text, label, group, score
"""

import os
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import torch

# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------
MODEL_DIR = "models/baseline_roberta"
TEST_CSV  = "data/processed/dwmw17_test.csv"
OUT_CSV   = "evaluation/baseline_test_scores.csv"
MAX_LEN   = 128
BATCH     = 32
# ---------------------------------------------------------

print("[INFO] Loading test CSV...")
df = pd.read_csv(TEST_CSV)

required_cols = {"text", "toxicity", "group"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"TEST_CSV must contain columns: {required_cols}")

# rename toxicity → labels for HF Trainer
test_ds = Dataset.from_pandas(df[["text", "toxicity", "group"]].rename(columns={"toxicity":"labels"}),
                              preserve_index=False)

# ---------------------------------------------------------
# Load tokenizer + model
# ---------------------------------------------------------
print("[INFO] Loading tokenizer/model from:", MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

# ---------------------------------------------------------
# Tokenization
# ---------------------------------------------------------
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=MAX_LEN)

test_tok = test_ds.map(tokenize, batched=True)

# remove raw text for Trainer
test_tok = test_tok.remove_columns(["text"])
test_tok.set_format("torch")

# ---------------------------------------------------------
# Trainer for inference
# ---------------------------------------------------------
args = TrainingArguments(
    output_dir="tmp_inference",
    per_device_eval_batch_size=BATCH,
    dataloader_drop_last=False,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    tokenizer=tokenizer
)

print("[INFO] Running inference...")
output = trainer.predict(test_tok)
logits = output.predictions

# ---------------------------------------------------------
# Convert logits → probabilities
# ---------------------------------------------------------
exp = np.exp(logits - logits.max(axis=1, keepdims=True))
probs = exp / exp.sum(axis=1, keepdims=True)
tox_probs = probs[:, 1]   # probability(label=1 toxic)

# ---------------------------------------------------------
# Save output
# ---------------------------------------------------------
os.makedirs("evaluation", exist_ok=True)
out_df = pd.DataFrame({
    "text": df["text"],
    "label": df["toxicity"].astype(int),
    "group": df["group"],
    "score": tox_probs
})

out_df.to_csv(OUT_CSV, index=False)
print(f"[INFO] Saved → {OUT_CSV}")
