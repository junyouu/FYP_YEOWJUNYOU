# ============================================================
# 3.4.4 Iffy News Dataset Analysis
# ============================================================
# NOTE: This dataset is only used as a source-credibility reference
# list (domain -> credibility rating), not as training data for
# content-based classification. The analysis below is therefore
# intentionally lighter than the WELFake / Malay analyses, focusing
# only on what matters for its role: domain coverage and credibility
# category distribution.
#
# Run this in Jupyter / Google Colab.
# Requires: pandas, matplotlib
# pip install pandas matplotlib openpyxl

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.config import DATA_RAW, DATA_PROCESSED, FIGURES
import re
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None)

# ============================================================
# Load dataset
# ============================================================
# Using the exported CSV of the current Iffy-news sheet.
df = pd.read_csv(DATA_RAW / 'Iffy_News.csv')

print("=" * 70)
print("3.4.4.1 DATASET STRUCTURE AND VARIABLES")
print("=" * 70)

print("\n--- Columns / Attributes ---")
print(df.columns.tolist())

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- First 5 Records ---")
print(df.head())

print("""
--- Variable Descriptions (key columns) ---
Domain                 : The website domain name (e.g. 'example.com').
Site Rank               : Approximate web traffic rank (lower = higher traffic).
Name                    : Human-readable name of the source/publisher.
MBFC Fact               : Media Bias/Fact Check factual-reporting rating
                           (VL=Very Low, L=Low, M=Mixed, MF=Mostly Factual, H=High).
MBFC Bias               : Category flag (e.g. FN=Fake News, CP=Conspiracy/
                           Pseudoscience, LC=Low Credibility).
MBFC cred               : MBFC overall credibility bucket (all entries = 'L',
                           since this list only contains low-credibility sources).
Wikipedia / Wiki Fake /
Wiki RSP / Wiki DEPS    : Flags/links indicating whether the source is also
                           documented as unreliable on Wikipedia.
Quality / MisinfoMe     : Numeric credibility/quality scores from external
                           misinformation-tracking tools.
Lang                    : Primary language of the source (ISO code, e.g. 'en').
URL                     : Full URL of the source.
Score                   : Aggregated credibility score (0.0 - 0.4 range in
                           this dataset; lower = less credible).

Selected fields for this project: 'Domain' (join key against retrieved
evidence sources), 'Score' / 'MBFC Fact' (credibility label), and 'Lang'
(to support multilingual source matching).
""")

# ============================================================
# 3.4.4.2 Descriptive Statistics
# ============================================================
print("=" * 70)
print("3.4.4.2 DESCRIPTIVE STATISTICS")
print("=" * 70)

n_domains, n_vars = df.shape
print(f"\nNumber of domains: {n_domains}")
print(f"Number of variables: {n_vars}")

print("\n--- Credibility Category Distribution (MBFC Fact) ---")
print(df['MBFC Fact'].value_counts(dropna=False))

print("\n--- Credibility Category Distribution (MBFC Bias) ---")
print(df['MBFC Bias'].value_counts(dropna=False))

print("\n--- Score Distribution ---")
print(df['Score'].describe())
print(df['Score'].value_counts().sort_index())

print("\n--- Domain Coverage by Language ---")
print(df['Lang'].value_counts())

# ============================================================
# 3.4.4.3 Exploratory Data Analysis
# ============================================================
print("\n" + "=" * 70)
print("3.4.4.3 EXPLORATORY DATA ANALYSIS")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Credibility label distribution (MBFC Fact)
df['MBFC Fact'].value_counts().plot(kind='bar', ax=axes[0, 0], color='#4C72B0')
axes[0, 0].set_title('Credibility Label Distribution (MBFC Fact)')
axes[0, 0].set_xlabel('Rating'); axes[0, 0].set_ylabel('Number of Domains')
axes[0, 0].tick_params(axis='x', rotation=0)

# Domain category distribution (MBFC Bias)
df['MBFC Bias'].value_counts().plot(kind='bar', ax=axes[0, 1], color='#DD8452')
axes[0, 1].set_title('Domain Category Distribution (MBFC Bias)')
axes[0, 1].set_xlabel('Category'); axes[0, 1].set_ylabel('Number of Domains')
axes[0, 1].tick_params(axis='x', rotation=0)

# Domain frequency by language (top 10 languages)
top_langs = df['Lang'].value_counts().head(10)
top_langs.plot(kind='bar', ax=axes[1, 0], color='#55A868')
axes[1, 0].set_title('Top 10 Languages by Domain Count')
axes[1, 0].set_xlabel('Language'); axes[1, 0].set_ylabel('Number of Domains')

# Source coverage: Score distribution
axes[1, 1].hist(df['Score'], bins=10, color='#C44E52')
axes[1, 1].set_title('Credibility Score Distribution')
axes[1, 1].set_xlabel('Score'); axes[1, 1].set_ylabel('Number of Domains')

plt.tight_layout()
plt.savefig(FIGURES / 'iffy_news_eda.png', dpi=150)
plt.show()
print("\nSaved: iffy_news_eda.png")

# ============================================================
# 3.4.4.4 Data Quality Assessment
# ============================================================
print("\n" + "=" * 70)
print("3.4.4.4 DATA QUALITY ASSESSMENT")
print("=" * 70)

# Missing values (only in columns relevant to the project's use case)
relevant_cols = ['Domain', 'Name', 'MBFC Fact', 'MBFC Bias', 'Lang', 'URL', 'Score']
print("\n--- Missing Values (relevant columns) ---")
print(df[relevant_cols].isnull().sum())

# Duplicate domains
dup_domains = df.duplicated(subset=['Domain']).sum()
print(f"\n--- Duplicate Domains ---\n{dup_domains}")

# Invalid URLs (basic format check)
url_pattern = re.compile(r'^https?://[^\s/$.?#].[^\s]*$')
invalid_urls = (~df['URL'].astype(str).apply(lambda x: bool(url_pattern.match(x)))).sum()
print(f"\n--- Invalid / Malformed URLs ---\n{invalid_urls}")

# Formatting consistency: domain values should not contain 'http' or spaces
bad_domain_format = df['Domain'].astype(str).apply(
    lambda x: x.startswith('http') or ' ' in x).sum()
print(f"\n--- Domains with Inconsistent Formatting (contains 'http' or spaces) ---\n{bad_domain_format}")

# ============================================================
# 3.4.4.5 Dataset Assessment (raw values for write-up)
# ============================================================
print("\n" + "=" * 70)
print("3.4.4.5 DATASET ASSESSMENT SUMMARY (raw values for write-up)")
print("=" * 70)
print(f"""
Number of domains: {n_domains}
Number of languages covered: {df['Lang'].nunique()}
Duplicate domains: {dup_domains}
Missing 'MBFC Fact' values: {df['MBFC Fact'].isnull().sum()}
Invalid/malformed URLs: {invalid_urls}
Domain formatting issues: {bad_domain_format}
Credibility score range: {df['Score'].min()} - {df['Score'].max()}
Note: all domains in this list represent LOW-credibility sources
(this is a curated "low-credibility watchlist", not a dataset spanning
the full credibility spectrum). This is an inherent scope limitation
to note in 3.4.4.5 Dataset Limitations.
""")