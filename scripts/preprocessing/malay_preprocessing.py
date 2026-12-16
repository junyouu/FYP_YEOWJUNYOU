# ============================================================
# 3.5.2 Malay Dataset Pre-processing
# ============================================================
# Used to train the MALAY misinformation classification model.
# Pipeline: attribute cleanup, missing value / duplicate checks, text
# cleaning, normalisation (stopwords + Sastrawi stemming), feature
# selection, train/test split, then TF-IDF fitted on TRAIN only.
#
# Label check (see PROGRESS.md): label 1 = real, 0 = fake, consistent
# with the one-hot 'fake' column. No remap needed.
#
# Stemming: each unique word is stemmed once (in parallel) and cached to
# data/processed/malay_stem_cache.json. src.preprocessing.malay patches
# PySastrawi's list-based dictionary into a set, which cut stemming from
# ~0.1-0.3 s to ~0.2 ms per word with identical output.
#
# Run from the project root:  python scripts/preprocessing/malay_preprocessing.py
# Requires: pandas, numpy, scipy, scikit-learn, PySastrawi, joblib

import json
import os
import sys
import time
from multiprocessing import Pool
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
from src.preprocessing.malay import MALAY_STOPWORDS, clean_text, stem

USE_STEMMING = True
STEM_CACHE = DATA_PROCESSED / "malay_stem_cache.json"


def stem_words(words):
    return [(w, stem(w)) for w in words]


def build_stem_map(unique_words):
    cache = json.loads(STEM_CACHE.read_text(encoding="utf-8")) if STEM_CACHE.exists() else {}
    todo = sorted(w for w in unique_words if w not in cache)
    print(f"Unique words: {len(unique_words):,} | cached: {len(unique_words) - len(todo):,} | to stem: {len(todo):,}")
    if todo:
        chunks = [todo[i:i + 2000] for i in range(0, len(todo), 2000)]
        t = time.time()
        with Pool(os.cpu_count()) as pool:
            for i, pairs in enumerate(pool.imap_unordered(stem_words, chunks), 1):
                cache.update(pairs)
                if i % 5 == 0 or i == len(chunks):
                    done = min(i * 2000, len(todo))
                    rate = done / (time.time() - t)
                    print(f"  stemmed {done:,}/{len(todo):,}  (~{(len(todo) - done) / rate / 60:.1f} min left)", flush=True)
        STEM_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"Stem cache saved -> {STEM_CACHE}")
    return cache


def main():
    # ============================================================
    # Load dataset
    # ============================================================
    df = pd.read_csv(DATA_RAW / "Malay.csv")
    original_records = len(df)
    print(f"Initial shape: {df.shape}")

    # ============================================================
    # 3.5.2.1 Removal of Unnecessary Attributes
    # ============================================================
    df = df.drop(columns=["tokens", "real", "fake"])
    print(f"\nRemaining columns: {df.columns.tolist()}")

    # ============================================================
    # 3.5.2.2 Missing Value Handling
    # ============================================================
    missing = df.isnull().sum().sum()
    print(f"\nMissing values: {missing}" + (" (no action required)" if missing == 0 else " - REVIEW"))

    # ============================================================
    # 3.5.2.3 Duplicate Removal
    # ============================================================
    dup_count = df.duplicated(subset=["news"]).sum()
    if dup_count:
        df = df.drop_duplicates(subset=["news"], keep="first").reset_index(drop=True)
    print(f"Duplicate records removed: {dup_count}")

    # ============================================================
    # 3.5.2.4 Text Cleaning
    # ============================================================
    print("\nCleaning text...")
    df["text_clean"] = df["rejoined"].apply(clean_text)

    # ============================================================
    # 3.5.2.5 Text Normalization (stopword removal + stemming)
    # ============================================================
    tokens = df["text_clean"].str.split().apply(lambda ws: [w for w in ws if w not in MALAY_STOPWORDS])
    if USE_STEMMING:
        print("\nStemming (Sastrawi, parallel, cached)...")
        stem_map = build_stem_map({w for ws in tokens for w in ws})
        tokens = tokens.apply(lambda ws: [stem_map[w] for w in ws])
    df["text_norm"] = tokens.str.join(" ")

    print("\n--- Example: Before vs After Normalisation ---")
    print("CLEANED   :", df["text_clean"].iloc[0][:200])
    print("NORMALISED:", df["text_norm"].iloc[0][:200])

    # ============================================================
    # 3.5.2.6 Feature Selection
    # ============================================================
    df_final = df[["rejoined", "label", "text_norm"]].copy()
    before_drop = len(df_final)
    df_final = df_final[df_final["text_norm"].str.len() > 0].reset_index(drop=True)
    print(f"\nDropped {before_drop - len(df_final)} rows that became empty after cleaning")

    # ============================================================
    # 3.5.2.7 Dataset Splitting  (done BEFORE TF-IDF to prevent leakage)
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
    # 3.5.2.8 TF-IDF Feature Extraction  (fit on TRAIN only)
    # ============================================================
    tfidf_vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X_train = tfidf_vectorizer.fit_transform(df_final.loc[train_idx, "text_norm"])
    X_test = tfidf_vectorizer.transform(df_final.loc[test_idx, "text_norm"])
    print(f"\nTF-IDF train/test shapes: {X_train.shape} / {X_test.shape}")

    # ============================================================
    # Save outputs
    # ============================================================
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    df_final.to_csv(DATA_PROCESSED / "malay_preprocessed.csv", index=False)
    sp.save_npz(DATA_PROCESSED / "malay_X_train_tfidf.npz", X_train)
    sp.save_npz(DATA_PROCESSED / "malay_X_test_tfidf.npz", X_test)
    np.save(DATA_PROCESSED / "malay_y_train.npy", y_train)
    np.save(DATA_PROCESSED / "malay_y_test.npy", y_test)
    joblib.dump(tfidf_vectorizer, MODELS / "malay_tfidf_vectorizer.joblib")

    print("\n" + "=" * 60)
    print("MALAY PRE-PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Original records:      {original_records}")
    print(f"Duplicates removed:    {dup_count}")
    print(f"Final usable records:  {len(df_final)}")
    print(f"TF-IDF feature count:  {X_train.shape[1]}")
    print(f"Train / Test split:    {X_train.shape[0]} / {X_test.shape[0]}")
    print(f"Saved data -> {DATA_PROCESSED}, vectorizer -> {MODELS}")


if __name__ == "__main__":   # required for multiprocessing on Windows
    main()
