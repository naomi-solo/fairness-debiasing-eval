#!/usr/bin/env python3
"""
Train adversarial-debiased RoBERTa toxicity classifier.

- Shared RoBERTa encoder
- Toxicity head (main task)
- Adversary head (predicts dialect group)
- Gradient Reversal Layer (pushes encoder to remove group info)

Outputs:
- saved model → models/roberta_adversarial/
- validation scores → evaluation/adversarial_val_scores.csv
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (
    AutoTokenizer,
    RobertaModel,
    RobertaConfig,
    RobertaPreTrainedModel,
    TrainingArguments,
    Trainer,
    set_seed,
)


# ================================================================
# CONFIG (mirrors your baseline exactly)
# ================================================================
MODEL_NAME = "roberta-base"
MAX_LEN = 128
EPOCHS = 3
LR = 2e-5
BATCH_TRN = 16
BATCH_EVL = 32
SEED = 42
LAMBDA_ADV = 0.7   # strength of debiasing (λ)

TRAIN_CSV = "data/processed/dwmw17_train.csv"
VAL_CSV   = "data/processed/dwmw17_val.csv"

OUT_DIR = "models/roberta_adversarial_0.7"
VAL_SCORES_OUT = "evaluation/adversarial_val_scores_0.7.csv"

os.makedirs("models", exist_ok=True)
os.makedirs("evaluation", exist_ok=True)

set_seed(SEED)


# ================================================================
# 1. GRADIENT REVERSAL LAYER
# ================================================================
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReversal(nn.Module):
    def __init__(self, lambda_):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GRL.apply(x, self.lambda_)


# ================================================================
# 2. ADVERSARIAL ROBERTA MODEL
#    (simple, matches your baseline style)
# ================================================================
class AdversarialRoberta(RobertaPreTrainedModel):
    """
    Shared encoder -> CLS -> two heads:
      - toxicity     : binary logit
      - adversary    : group logits (AAE vs non-AAE)
    """

    def __init__(self, config, adv_lambda=0.5):
        super().__init__(config)

        self.roberta = RobertaModel(config)
        hidden = config.hidden_size

        # Main toxicity head
        self.classifier = nn.Linear(hidden, 2)   # same 2-class output as baseline

        # Adversary head
        self.grl = GradientReversal(adv_lambda)
        self.adv_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2)  # group: 0/1
        )

        self.post_init()

    def forward(self,
                input_ids=None,
                attention_mask=None,
                labels=None,
                group=None,
                **kwargs):

        outputs = self.roberta(input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]

        # Main logits
        tox_logits = self.classifier(pooled)

        # --- EVAL MODE ---
        # If group labels are not provided during eval, return ONLY main logits.
        if group is None:
            return {"logits": tox_logits}

        # --- TRAIN MODE ---
        adv_h = self.grl(pooled)
        adv_logits = self.adv_head(adv_h)

        return {
            "logits": tox_logits,
            "adv_logits": adv_logits
        }




# ================================================================
# 3. DATASET LOADER
# ================================================================
def encode_group(x):
    """
    Convert group column into {0,1}
    """
    if isinstance(x, str):
        return 1 if x.lower() == "aae" else 0
    return int(x)


# ================================================================
# 4. CUSTOM TRAINER
# ================================================================
class AdvTrainer(Trainer):
    """
    Loss = task_loss - λ * adv_loss
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # If no group label exists → evaluation mode → return normal CE loss
        if "group" not in inputs:
            outputs = model(**inputs)
            logits = outputs["logits"]
            labels = inputs["labels"]
            loss = F.cross_entropy(logits, labels)
            return (loss, outputs) if return_outputs else loss

        # Training mode (group exists)
        labels = inputs["labels"]
        group = inputs["group"]

        outputs = model(**inputs)
        logits = outputs["logits"]
        adv_logits = outputs["adv_logits"]

        loss_task = F.cross_entropy(logits, labels)
        loss_adv  = F.cross_entropy(adv_logits, group)
        loss = loss_task - LAMBDA_ADV * loss_adv

        return (loss, outputs) if return_outputs else loss




# ================================================================
# Load Data
# ================================================================
train_df = pd.read_csv(TRAIN_CSV)
val_df   = pd.read_csv(VAL_CSV)

# Add group column for training
train_df["group"] = train_df["group"].apply(encode_group)
val_df["group"]   = val_df["group"].apply(encode_group)

train_ds = Dataset.from_pandas(train_df[["text","toxicity","group"]].rename(columns={"toxicity":"labels"}))
val_ds   = Dataset.from_pandas(val_df[["text","toxicity"]].rename(columns={"toxicity":"labels"}))

# ================================================================
# Tokenize
# ================================================================
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    enc = tok(batch["text"], truncation=True, padding="max_length", max_length=MAX_LEN)
    enc["labels"] = batch["labels"]
    enc["group"]  = batch["group"]
    return enc

def tokenize_val(batch):
    enc = tok(batch["text"], truncation=True, padding="max_length", max_length=MAX_LEN)
    enc["labels"] = batch["labels"]
    return enc

train_tok = train_ds.map(tokenize, batched=True)
val_tok   = val_ds.map(tokenize_val, batched=True)


# ================================================================
# Model
# ================================================================
config = RobertaConfig.from_pretrained(MODEL_NAME)
model = AdversarialRoberta.from_pretrained(MODEL_NAME, config=config, adv_lambda=LAMBDA_ADV)


# ================================================================
# Metrics (same as baseline)
# ================================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
        "auc": roc_auc_score(labels, logits[:, 1])
    }


# ================================================================
# Training Arguments
# ================================================================
args = TrainingArguments(
    output_dir=OUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH_TRN,
    per_device_eval_batch_size=BATCH_EVL,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    fp16=torch.cuda.is_available(),
    logging_steps=100,
    report_to="none"
)

trainer = AdvTrainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    tokenizer=tok,
    compute_metrics=compute_metrics,
)


# ================================================================
# Train
# ================================================================
trainer.train()
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)

print(f"[INFO] Adversarial model saved → {OUT_DIR}")


# ================================================================
# Save VAL predictions
# ================================================================
pred = trainer.predict(val_tok)
logits = pred.predictions
exp = np.exp(logits - logits.max(axis=1, keepdims=True))
probs = exp / exp.sum(axis=1, keepdims=True)

out = pd.DataFrame({
    "text": val_df["text"],
    "label": val_df["toxicity"],
    "score": probs[:, 1],
    "group": val_df["group"]
})

out.to_csv(VAL_SCORES_OUT, index=False)
print(f"[INFO] Saved validation probabilities → {VAL_SCORES_OUT}")
print("[INFO] Training completed.")
