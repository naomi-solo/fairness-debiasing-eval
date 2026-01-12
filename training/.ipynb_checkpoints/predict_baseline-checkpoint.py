#!/usr/bin/env python3
"""
Load baseline model and predict on test split.

Produces:
- baseline_test_scores.csv (used for fairness evaluation)
"""

import os
import pandas as pd
import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------
MODEL_DIR = "models/baseline_roberta"
TEST_CSV = "data/processed/dwmw17_test.csv"
OUT_CSV = "evaluation/baseline_test_scores.csv"

os.makedirs("evaluation", exist_ok=True)

# ---------------------------------------------------------------
# Load test set
# ---------------------------------------------------------------
test_df = pd.read_csv(TEST_CSV)
test_ds = Dataset.from_pandas(test_df[["text","toxicity"]].rename(columns={"toxicity":"labels"}))

# ---------------------------------------------------------------
# Load model + tokenizer
# ---------------------------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

# GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ---------------------------------------------------------------
# Tokenize
# ---------------------------------------------------------------
def tokenize(batch):
    return tok(batch["text"], truncation=True, padding="max_length", max_length=128)

test_tok = test_ds.map(tokenize, batched=True)

# ---------------------------------------------------------------
# Predict
# ---------------------------------------------------------------
all_logits = []
model.eval()

with torch.no_grad():
    for batch in test_tok.to_pytorch(batch_size=32):
        input_ids = batch["input_ids"].to(device)
        attention = batch["attention_mask"].to(device)

        logits = model(input_ids, attention_mask=attention).logits
        all_logits.append(logits.cpu().numpy())

logits = np.vstack(all_logits)

exp = np.exp(logits - logits.max(axis=1, keepdims=True))
probs = exp / exp.sum(axis=1, keepdims=True)

out = pd.DataFrame({
    "text": test_df["text"],
    "label": test_df["toxicity"],
    "score": probs[:,1],
})

out.to_csv(OUT_CSV, index=False)
print(f"[INFO] Saved test probabilities → {OUT_CSV}")
