#!/usr/bin/env python3
"""
Predict toxicity using the adversarially trained RoBERTa model
WITHOUT importing any training code.

Outputs:
- evaluation/adversarial_test_scores.csv
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import AutoTokenizer, RobertaModel, RobertaConfig, RobertaPreTrainedModel

# ================================================================
# CONFIG
# ================================================================
MODEL_DIR = "models/roberta_adversarial_0.7"
TEST_CSV  = "data/processed/dwmw17_test.csv"      # or test set
OUT_CSV   = "evaluation/adversarial_test_scores_0.7.csv"
MAX_LEN   = 128
BATCH     = 32
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================
# SAME MODEL CLASS (copied here to avoid importing training script)
# ================================================================
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg(), None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=0.5):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversal.apply(x, self.lambda_)


class AdversarialRoberta(RobertaPreTrainedModel):
    """
    EXACT same architecture used during training.
    """

    def __init__(self, config, adv_lambda=0.5):
        super().__init__(config)

        self.roberta = RobertaModel(config)
        hidden = config.hidden_size

        # Main head (toxicity)
        self.classifier = nn.Linear(hidden, 2)

        # Adversary head (unused during eval)
        self.grl = GradientReversalLayer(adv_lambda)
        self.adv_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2)
        )

        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        """
        During prediction we ONLY return toxicity logits.
        """
        outputs = self.roberta(input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]

        tox_logits = self.classifier(pooled)
        return {"logits": tox_logits}


# ================================================================
# LOAD MODEL + TOKENIZER
# ================================================================
print("[INFO] Loading adversarial model from disk...")

config = RobertaConfig.from_pretrained(MODEL_DIR)
model = AdversarialRoberta.from_pretrained(MODEL_DIR, config=config)
model.to(DEVICE)
model.eval()

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

print("[INFO] Model loaded ✔")


# ================================================================
# LOAD DATA
# ================================================================
df = pd.read_csv(TEST_CSV)

ds = Dataset.from_pandas(
    df[["text", "toxicity", "group"]].rename(columns={"toxicity": "labels"})
)

def tokenize(batch):
    enc = tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN
    )
    return enc

tok_ds = ds.map(tokenize, batched=True)
tok_ds.set_format(
    type="torch",
    columns=["input_ids", "attention_mask"]
)

# ================================================================
# PREDICT
# ================================================================
print("[INFO] Performing predictions...")

all_logits = []
loader = torch.utils.data.DataLoader(tok_ds, batch_size=BATCH)

for batch in loader:
    input_ids = batch["input_ids"].to(DEVICE)
    attention_mask = batch["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs["logits"]

    all_logits.append(logits.cpu())

all_logits = torch.cat(all_logits, dim=0).numpy()

# softmax → probability toxicity=1
exp = np.exp(all_logits - all_logits.max(axis=1, keepdims=True))
probs = exp / exp.sum(axis=1, keepdims=True)
tox_prob = probs[:, 1]


# ================================================================
# SAVE OUTPUT
# ================================================================
out = pd.DataFrame({
    "text": df["text"],
    "label": df["toxicity"],
    "score": tox_prob,
    "group": df["group"]
})

os.makedirs("evaluation", exist_ok=True)
out.to_csv(OUT_CSV, index=False)

print(f"[INFO] Saved predictions → {OUT_CSV}")
print("[INFO] Completed ✔")
