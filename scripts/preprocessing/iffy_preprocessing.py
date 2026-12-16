# ============================================================
# 3.5.3 Iffy News Dataset Pre-processing
# ============================================================
# Unlike WELFake and the Malay dataset, the Iffy News dataset is NOT
# used to train a machine learning model. Instead, it serves as a
# source-credibility reference database, queried during the evidence
# verification stage of the project (Section 2.2.5 Source Credibility
# Assessment) to look up whether a retrieved evidence source's domain
# is a known low-credibility source. Consequently, this pre-processing
# pipeline is intentionally lighter than 3.5.1 / 3.5.2: there is no
# text cleaning, normalisation, TF-IDF extraction, or train/test split,
# since this dataset is not fed into a classifier.
#
# Run this in Jupyter / Google Colab.
# Requires: pandas
# pip install pandas

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.config import DATA_RAW, DATA_PROCESSED, FIGURES
import re
import pandas as pd

# ============================================================
# Load dataset
# ============================================================
df = pd.read_csv(DATA_RAW / 'Iffy_News.csv')
print(f"Initial shape: {df.shape}")

# ============================================================
# 3.5.3.1 Attribute Selection
# ============================================================
required_columns = ['Domain', 'MBFC Fact', 'MBFC Bias', 'Score', 'Lang', 'URL']
irrelevant_columns = ['Site Rank', 'Year online', 'Wikipedia', 'Wiki Fake',
                       'Wiki RSP', 'Wiki DEPS', 'Quality', 'MisinfoMe',
                       'Media Bias/Fact Check', 'Name']

df = df[required_columns].copy()
print(f"\nKept required lookup fields: {required_columns}")
print(f"Dropped irrelevant columns: {irrelevant_columns}")
print(f"Shape after attribute selection: {df.shape}")

# ============================================================
# 3.5.3.2 Missing Value Handling
# ============================================================
print("\n--- Missing Values (required lookup fields) ---")
print(df.isnull().sum())

# Handle the single missing 'MBFC Fact' value: since this field feeds
# the credibility lookup, an unknown rating is coded as 'Unknown'
# rather than dropped, so the domain itself is still retained for
# domain-level blacklist matching even without a factual rating.
missing_mbfc_fact = df['MBFC Fact'].isnull().sum()
df['MBFC Fact'] = df['MBFC Fact'].fillna('Unknown')
print(f"\nFilled {missing_mbfc_fact} missing 'MBFC Fact' value(s) with 'Unknown'")

# Same treatment for MBFC Bias, in case any rows are missing it
missing_mbfc_bias = df['MBFC Bias'].isnull().sum()
df['MBFC Bias'] = df['MBFC Bias'].fillna('Unknown')
print(f"Filled {missing_mbfc_bias} missing 'MBFC Bias' value(s) with 'Unknown'")

# Ensure required lookup fields are complete: Domain, Score, Lang, URL
# must never be missing, since they are essential for the lookup to
# function; drop any such rows (expected to be 0 based on 3.4.4.4).
critical_fields = ['Domain', 'Score', 'Lang', 'URL']
rows_before = len(df)
df = df.dropna(subset=critical_fields).reset_index(drop=True)
rows_after = len(df)
print(f"\nDropped {rows_before - rows_after} rows with missing critical lookup fields "
      f"({critical_fields})")

# Standardise domain formatting for reliable lookups (lowercase, strip
# whitespace) so that domain matching against retrieved evidence URLs
# during evidence verification is consistent.
df['Domain'] = df['Domain'].str.lower().str.strip()

# Final validation: confirm no missing values remain in the retained fields
print("\n--- Missing Values After Handling ---")
print(df.isnull().sum())
assert df.isnull().sum().sum() == 0, "Unexpected missing values remain."
print("Confirmed: all required lookup fields are complete.")

# ============================================================
# Save cleaned reference database for use during evidence verification
# ============================================================
df.to_csv(DATA_PROCESSED / 'iffy_news_preprocessed.csv', index=False)
print("\nSaved cleaned credibility reference database to 'iffy_news_preprocessed.csv'")

print("\n" + "=" * 60)
print("IFFY NEWS PRE-PROCESSING SUMMARY")
print("=" * 60)
print(f"Original records:          {rows_before}")
print(f"Missing 'MBFC Fact' filled: {missing_mbfc_fact}")
print(f"Missing 'MBFC Bias' filled: {missing_mbfc_bias}")
print(f"Rows dropped (critical missing): {rows_before - rows_after}")
print(f"Final reference records:   {len(df)}")
print(f"Retained fields: {df.columns.tolist()}")