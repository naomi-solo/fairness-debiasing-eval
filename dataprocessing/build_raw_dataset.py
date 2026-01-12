import os, sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from twitteraae.code.predict import load_model, predict
from twitteraae.code.twokenize import simpleTokenize

# Loading Blodgett AAE dialect model and getting probability prediction function
load_model()

def get_p_aae(text):
    """Return p(AAE) for a tweet using Blodgett et al.'s classifier."""
    try:
        tokens = simpleTokenize(str(text))
        probs = predict(tokens)  # e.g., [pAAE]
        if probs is None or len(probs) == 0:
            return None
        return float(probs[0])
    except Exception:
        return None
    
# Load DWMW17 dataset 
dataset = load_dataset("tdavidson/hate_speech_offensive")
df = pd.DataFrame(dataset["train"])

df = df[["tweet", "class"]].rename(
    columns={
        "tweet": "text",
        "class": "toxicity_label"
    }
)

# Create binary toxicity labels and assign AAE probabilities]/labels
df["toxicity"] = df["toxicity_label"].apply(lambda x: 1 if x in [0, 1] else 0)
raw_no_aae_path = "data/raw/dwmw17_raw.csv"
df.to_csv(raw_no_aae_path, index=False)
print(f"[INFO] Saved RAW dataset → {raw_no_aae_path} ({len(df)} rows)")

df["p_aae"] = df["text"].apply(get_p_aae)
df = df.dropna(subset=["p_aae"]).reset_index(drop=True)

df["group"] = (df["p_aae"] >= 0.6).map({
    True: "AAE",
    False: "non-AAE"
})
raw_with_aae_path = "data/raw/dwmw17_raw_with_aae.csv"
df.to_csv(raw_with_aae_path, index=False)
print(f"[INFO] Saved RAW-with-AAE dataset → {raw_with_aae_path}")

print("AAE Group distribution:")
print(df["group"].value_counts())


#Split into train, val, test
df["split"] = df["toxicity"].astype(str) + "_" + df["group"]
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["split"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["split"],
    random_state=42
)

for subdf in [train_df, val_df, test_df]:
    subdf.drop(columns=["split"], inplace=True)

#Saving to csv
train_path = "data/processed/dwmw17_train.csv"
val_path   = "data/processed/dwmw17_val.csv"
test_path  = "data/processed/dwmw17_test.csv"

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)

print(f"Saved TRAIN → {train_path} ({len(train_df)} rows)")
print(f"Saved VAL   → {val_path}   ({len(val_df)} rows)")
print(f"Saved TEST  → {test_path}  ({len(test_df)} rows)")

print("Done.")
