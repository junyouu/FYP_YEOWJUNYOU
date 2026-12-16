# ============================================================
# 3.5.1 WELFake Dataset Pre-processing
# ============================================================
# WELFake is used to train the ENGLISH misinformation classification
# model. Pipeline: attribute cleanup, label remap, missing values,
# duplicate removal, text cleaning, normalisation, feature selection,
# train/test split, then TF-IDF fitted on the TRAINING split only.
#
# Run from the project root:  python scripts/preprocessing/welfake_preprocessing.py
# Requires: pandas, numpy, scipy, scikit-learn, nltk, joblib

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, DATA_RAW, MODELS, RANDOM_STATE, TEST_SIZE, TFIDF_PARAMS
from src.preprocessing.english import clean_text, normalize_text

# ============================================================
# Load dataset
# ============================================================
df = pd.read_csv(DATA_RAW / "WELFake_Dataset.csv")
print(f"Initial shape: {df.shape}")

# ============================================================
# Label remap
# ============================================================
df["label"] = 1 - df["label"]
print(f"Label remapped to 1=real/0=fake: {df['label'].value_counts().to_dict()}")

# ============================================================
# 3.5.1.1 Removal of Unnecessary Attributes
# ============================================================
df = df.drop(columns=["Unnamed: 0"])
print(f"\nAfter removing 'Unnamed: 0': {df.shape}")

# ============================================================
# 3.5.1.2 Missing Value Handling
# ============================================================
print(f"\nMissing title/text before: {df['title'].isnull().sum()} / {df['text'].isnull().sum()}")
# Fill rather than drop: the other field may still carry useful content.
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

# ============================================================
# 3.5.1.3 Duplicate Removal
# ============================================================
rows_before = len(df)
df = df.drop_duplicates(subset=["title", "text"], keep="first").reset_index(drop=True)
rows_after = len(df)
print(f"Removed {rows_before - rows_after} duplicate (title + text) records -> {df.shape}")

# ============================================================
# 3.5.1.4 Text Cleaning  /  3.5.1.5 Text Normalization
# ============================================================
print("\nCleaning + normalising (stopwords, lemmatisation)...")
df["title_norm"] = df["title"].apply(clean_text).apply(normalize_text)
df["text_norm"] = df["text"].apply(clean_text).apply(normalize_text)

# ============================================================
# 3.5.1.6 Feature Selection
# ============================================================
df_final = df[["title", "text", "label", "title_norm", "text_norm"]].copy()
df_final["combined_norm"] = (df_final["title_norm"] + " " + df_final["text_norm"]).str.strip()

before_drop = len(df_final)
df_final = df_final[df_final["combined_norm"].str.len() > 0].reset_index(drop=True)
print(f"Dropped {before_drop - len(df_final)} rows that became empty after cleaning")

# ============================================================
# 3.5.1.7 Dataset Splitting  (done BEFORE TF-IDF to prevent leakage)
# ============================================================
train_idx, test_idx = train_test_split(
    np.arange(len(df_final)), test_size=TEST_SIZE,
    random_state=RANDOM_STATE, stratify=df_final["label"],
)
df_final["split"] = "train"
df_final.loc[test_idx, "split"] = "test"

y_train = df_final.loc[train_idx, "label"].values
y_test = df_final.loc[test_idx, "label"].values
print(f"\nTrain / Test: {len(train_idx)} / {len(test_idx)}")
print(f"Train class counts [fake, real]: {np.bincount(y_train)}")
print(f"Test  class counts [fake, real]: {np.bincount(y_test)}")

# ============================================================
# 3.5.1.8 TF-IDF Feature Extraction  (fit on TRAIN only)
# ============================================================
tfidf_vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
X_train = tfidf_vectorizer.fit_transform(df_final.loc[train_idx, "combined_norm"])
X_test = tfidf_vectorizer.transform(df_final.loc[test_idx, "combined_norm"])
print(f"\nTF-IDF train/test shapes: {X_train.shape} / {X_test.shape}")

# ============================================================
# Save outputs
# ============================================================
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

df_final.to_csv(DATA_PROCESSED / "welfake_preprocessed.csv", index=False)
sp.save_npz(DATA_PROCESSED / "welfake_X_train_tfidf.npz", X_train)
sp.save_npz(DATA_PROCESSED / "welfake_X_test_tfidf.npz", X_test)
np.save(DATA_PROCESSED / "welfake_y_train.npy", y_train)
np.save(DATA_PROCESSED / "welfake_y_test.npy", y_test)
joblib.dump(tfidf_vectorizer, MODELS / "welfake_tfidf_vectorizer.joblib")

print("\n" + "=" * 60)
print("WELFAKE PRE-PROCESSING SUMMARY")
print("=" * 60)
print(f"Original records:      {rows_before}")
print(f"After deduplication:   {rows_after}")
print(f"Final usable records:  {len(df_final)}")
print(f"TF-IDF feature count:  {X_train.shape[1]}")
print(f"Train / Test split:    {X_train.shape[0]} / {X_test.shape[0]}")
print(f"Saved data -> {DATA_PROCESSED}, vectorizer -> {MODELS}")
