"""
generate_cda_data.py

Creates NON-TOXIC AAE counterfactuals using your VALUE-style
AAE generator for fairness debiasing of toxicity classification.

Final clean version:
- Uses the correct label column: toxicity
- Ignores outdated toxicity_label
- Outputs SAME schema as dwmw17_train.csv
"""

import pandas as pd
from tqdm import tqdm
from counterfactual_creation import to_aae

# --------------------------------------------------------------
# File paths
# --------------------------------------------------------------
TRAIN_PATH = "data/processed/dwmw17_train.csv"
OUT_PATH   = "data/processed/dwmw17_train_cda.csv"

print("Loading training data...")
df = pd.read_csv(TRAIN_PATH)

# --------------------------------------------------------------
# 1. Select NON-AAE + NON-TOXIC rows for augmentation
# --------------------------------------------------------------
candidates = df[
    (df["group"].str.lower() == "non-aae") &
    (df["toxicity"] == 0)
]

print(f"Found {len(candidates)} eligible tweets for CDA.")

# --------------------------------------------------------------
# 2. Generate counterfactual AAE versions
# --------------------------------------------------------------
counterfactual_rows = []

print("Generating AAE counterfactual tweets...")
for idx, row in tqdm(candidates.iterrows(), total=len(candidates)):

    original_text = row["text"]
    cf_text = to_aae(original_text)

    # Skip if output unchanged (rare but possible)
    if cf_text.strip().lower() == original_text.strip().lower():
        continue

    counterfactual_rows.append({
        "text": cf_text,
        "toxicity": 0,         # ALWAYS non-toxic
        "group": "AAE"         # Counterfactual dialect
    })

df_cda = pd.DataFrame(counterfactual_rows)
print(f"Generated {len(df_cda)} counterfactual examples.")

# --------------------------------------------------------------
# 3. Combine original + counterfactuals
# --------------------------------------------------------------
df_aug = pd.concat([df, df_cda], ignore_index=True)

# --------------------------------------------------------------
# 4. Save
# --------------------------------------------------------------
df_aug.to_csv(OUT_PATH, index=False)
print(f"SAVED CDA dataset → {OUT_PATH}")
