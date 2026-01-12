#!/usr/bin/env python3
"""
Train baseline toxicity classifier (RoBERTa-base) on DWMW17.

Produces:
- saved model in models/baseline_roberta/
- baseline_val_scores.csv (needed for fairness thresholding)
"""

import os
import pandas as pd
import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
MODEL_NAME = "roberta-base"
MAX_LEN = 128
EPOCHS = 3
LR = 2e-5
BATCH_TRN = 16
BATCH_EVL = 32
SEED = 42

TRAIN_CSV = "data/processed/dwmw17_train.csv"
VAL_CSV   = "data/processed/dwmw17_val.csv"

OUT_DIR = "models/baseline_roberta"
VAL_SCORES_OUT = "evaluation/baseline_val_scores.csv"

os.makedirs("models", exist_ok=True)
os.makedirs("evaluation", exist_ok=True)

set_seed(SEED)

# ---------------------------------------------------------------------
# Load Data
# ---------------------------------------------------------------------
train_df = pd.read_csv(TRAIN_CSV)
val_df   = pd.read_csv(VAL_CSV)

train_ds = Dataset.from_pandas(train_df[["text","toxicity"]].rename(columns={"toxicity":"labels"}))
val_ds   = Dataset.from_pandas(val_df[["text","toxicity"]].rename(columns={"toxicity":"labels"}))

# ---------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tok(batch["text"], truncation=True, padding="max_length", max_length=MAX_LEN)

train_tok = train_ds.map(tokenize, batched=True)
val_tok   = val_ds.map(tokenize, batched=True)

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def compute_metrics(pred):
    logits, labels = pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
        "auc": roc_auc_score(labels, logits[:, 1])
    }

# ---------------------------------------------------------------------
# Training Arguments
# ---------------------------------------------------------------------
args = TrainingArguments(
    output_dir=OUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH_TRN,
    per_device_eval_batch_size=BATCH_EVL,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    fp16=torch.cuda.is_available(),
    logging_steps=100,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    tokenizer=tok,
    compute_metrics=compute_metrics
)

# ---------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------
trainer.train()

trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print(f"[INFO] Baseline model saved → {OUT_DIR}")

# ---------------------------------------------------------------------
# Save VAL predictions
# ---------------------------------------------------------------------
pred = trainer.predict(val_tok)
logits = pred.predictions
exp = np.exp(logits - logits.max(axis=1, keepdims=True))
probs = exp / exp.sum(axis=1, keepdims=True)

out = pd.DataFrame({
    "text": val_df["text"],
    "label": val_df["toxicity"],
    "score": probs[:, 1],
})

out.to_csv(VAL_SCORES_OUT, index=False)
print(f"[INFO] Saved validation probabilities → {VAL_SCORES_OUT}")

print("[INFO] Training completed.")
