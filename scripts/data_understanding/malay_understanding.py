# ============================================================
# 3.4.3 Malay Fake News Classification Dataset Analysis
# ============================================================
# Run this in Jupyter / Google Colab.
# Requires: pandas, matplotlib, wordcloud, scikit-learn
# pip install pandas matplotlib wordcloud scikit-learn

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.config import DATA_RAW, DATA_PROCESSED, FIGURES
import re
import ast
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer

pd.set_option('display.max_columns', None)

# ------------------------------------------------------------
# A compact Malay stopword list (NLTK does not provide Malay
# stopwords natively). Extend this list as needed.
# ------------------------------------------------------------
MALAY_STOPWORDS = set("""
yang di ke dari pada dan atau ini itu untuk dengan dalam adalah akan
telah tidak juga sebagai oleh kerana sudah ada bagi dia mereka kita
kami saya anda kamu nya nya. tetapi kepada seperti hingga sehingga
selepas sebelum antara semua setiap beberapa lagi masih boleh mahu
dapat perlu harus jika kalau bahawa apabila ialah iaitu berikutan
""".split())

# ============================================================
# Load dataset
# ============================================================
df = pd.read_csv(DATA_RAW / 'Malay.csv')

print("=" * 70)
print("3.4.3.1 DATASET STRUCTURE AND VARIABLES")
print("=" * 70)

print("\n--- Columns / Attributes ---")
print(df.columns.tolist())

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- First 5 Records ---")
print(df.head())

print("""
--- Variable Descriptions ---
news     : Raw Malay-language news article text (free text).
tokens   : Pre-tokenised list of words derived from 'news'.
rejoined : Cleaned, whitespace-joined reconstruction of the tokenised text.
length   : Word count of each article (pre-computed).
label    : TARGET VARIABLE. Binary integer: 1 = Real, 0 = Fake.
real     : One-hot encoded column, duplicates 'label' information.
fake     : One-hot encoded column, duplicates 'label' information (inverse).

Selected features for modelling: 'rejoined' (or 'news') as textual input;
'label' as the target/output variable. 'tokens', 'real', 'fake' are
redundant and will be dropped or consolidated during pre-processing.
""")

# ============================================================
# 3.4.3.2 Descriptive Statistics
# ============================================================
print("=" * 70)
print("3.4.3.2 DESCRIPTIVE STATISTICS")
print("=" * 70)

n_obs, n_vars = df.shape
print(f"\nNumber of observations: {n_obs}")
print(f"Number of variables: {n_vars}")

print("\n--- Class Distribution ---")
class_counts = df['label'].value_counts()
class_pct = df['label'].value_counts(normalize=True) * 100
print(pd.DataFrame({'Count': class_counts, 'Percentage (%)': class_pct.round(2)}))

# Article length (word count already provided; character count computed)
df['char_count'] = df['news'].apply(lambda x: len(str(x)))

print("\n--- Article Length Statistics (Word Count, 'length' column) ---")
print(df['length'].describe())

print("\n--- Article Length Statistics (Character Count) ---")
print(df['char_count'].describe())

# Vocabulary statistics (computed incrementally to avoid holding the
# entire corpus as one giant string/list in memory)
total_tokens = 0
vocab = set()
for txt in df['rejoined']:
    words = str(txt).lower().split()
    total_tokens += len(words)
    vocab.update(words)

print(f"\n--- Vocabulary Statistics ---")
print(f"Total word tokens (all articles combined): {total_tokens}")
print(f"Unique vocabulary size: {len(vocab)}")
print(f"Average vocabulary richness (unique/total): {len(vocab)/total_tokens:.4f}")

# ============================================================
# 3.4.3.3 Exploratory Data Analysis
# ============================================================
print("\n" + "=" * 70)
print("3.4.3.3 EXPLORATORY DATA ANALYSIS")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Fake vs Real class distribution
df['label'].map({1: 'Real', 0: 'Fake'}).value_counts().plot(
    kind='bar', ax=axes[0, 0], color=['#4C72B0', '#DD8452'])
axes[0, 0].set_title('Fake vs Real Class Distribution')
axes[0, 0].set_xlabel('Class'); axes[0, 0].set_ylabel('Count')
axes[0, 0].tick_params(axis='x', rotation=0)

# Article length distribution (word count)
axes[0, 1].hist(df['length'], bins=50, color='#4C72B0')
axes[0, 1].set_title('Article Length Distribution (Word Count)')
axes[0, 1].set_xlabel('Word Count'); axes[0, 1].set_ylabel('Frequency')

# Word count distribution by class
axes[1, 0].hist(df[df['label'] == 1]['length'], bins=50, alpha=0.6,
                 label='Real', color='#4C72B0')
axes[1, 0].hist(df[df['label'] == 0]['length'], bins=50, alpha=0.6,
                 label='Fake', color='#DD8452')
axes[1, 0].set_title('Word Count Distribution by Class')
axes[1, 0].set_xlabel('Word Count'); axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# Character count distribution
axes[1, 1].hist(df['char_count'], bins=50, color='#55A868')
axes[1, 1].set_title('Character Count Distribution')
axes[1, 1].set_xlabel('Character Count'); axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(FIGURES / 'malay_eda_distributions.png', dpi=150)
plt.show()
print("\nSaved: malay_eda_distributions.png")

# --- Cleaning helper for word cloud / frequency analysis only ---
def simple_clean_malay(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = [w for w in text.split() if w not in MALAY_STOPWORDS and len(w) > 2]
    return tokens

sample_df = df.sample(n=min(10000, len(df)), random_state=42)
sample_tokens = sample_df['rejoined'].apply(simple_clean_malay)
all_tokens_flat = [tok for tokens in sample_tokens for tok in tokens]

# Word Cloud
wc = WordCloud(width=1000, height=500, background_color='white',
                max_words=150).generate(' '.join(all_tokens_flat))
plt.figure(figsize=(12, 6))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title('Malay Dataset Word Cloud (sampled articles, stopwords removed)')
plt.savefig(FIGURES / 'malay_wordcloud.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: malay_wordcloud.png")

# Top 20 frequent Malay words
word_freq = Counter(all_tokens_flat)
top20 = word_freq.most_common(20)
print("\n--- Top 20 Frequent Malay Words ---")
for word, freq in top20:
    print(f"{word:15s} {freq}")

plt.figure(figsize=(10, 6))
words, freqs = zip(*top20)
plt.barh(words[::-1], freqs[::-1], color='#4C72B0')
plt.title('Top 20 Frequent Malay Words')
plt.xlabel('Frequency')
plt.tight_layout()
plt.savefig(FIGURES / 'malay_top20_words.png', dpi=150)
plt.show()
print("Saved: malay_top20_words.png")

# Bigram analysis
cleaned_texts = [' '.join(tok) for tok in sample_tokens if len(tok) > 0]
bigram_vec = CountVectorizer(ngram_range=(2, 2), max_features=20)
bigram_matrix = bigram_vec.fit_transform(cleaned_texts)
bigram_counts = bigram_matrix.sum(axis=0).A1
bigram_names = bigram_vec.get_feature_names_out()
bigram_freq = sorted(zip(bigram_names, bigram_counts), key=lambda x: -x[1])

print("\n--- Top 20 Bigrams ---")
for bg, freq in bigram_freq:
    print(f"{bg:30s} {freq}")

# Trigram analysis
trigram_vec = CountVectorizer(ngram_range=(3, 3), max_features=20)
trigram_matrix = trigram_vec.fit_transform(cleaned_texts)
trigram_counts = trigram_matrix.sum(axis=0).A1
trigram_names = trigram_vec.get_feature_names_out()
trigram_freq = sorted(zip(trigram_names, trigram_counts), key=lambda x: -x[1])

print("\n--- Top 20 Trigrams ---")
for tg, freq in trigram_freq:
    print(f"{tg:40s} {freq}")

# ============================================================
# 3.4.3.4 Data Quality Assessment
# ============================================================
print("\n" + "=" * 70)
print("3.4.3.4 DATA QUALITY ASSESSMENT")
print("=" * 70)

# Missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# Duplicate records
dup_count = df.duplicated(subset=['news']).sum()
print(f"\n--- Duplicate Records (news) ---\n{dup_count}")

# Encoding consistency: detect non-UTF8-safe / mojibake-style characters
def has_encoding_issue(text):
    return bool(re.search(r'[Ã¢â€œ]', str(text)))

encoding_issues = df['news'].apply(has_encoding_issue).sum()
print(f"\n--- Rows with Possible Encoding Issues (mojibake patterns) ---\n{encoding_issues}")

# Empty documents
empty_docs = (df['length'] == 0).sum()
print(f"\n--- Empty Documents (0 words) ---\n{empty_docs}")

# Special characters
special_pattern = re.compile(r'[^a-zA-Z0-9\s.,!?\'"-]')
special_count = df['news'].apply(lambda x: bool(special_pattern.search(str(x)))).sum()
print(f"\n--- Articles Containing Unusual Special Characters ---\n{special_count}")

# Language consistency check: proportion of common Malay stopwords present
# (a rough heuristic — if an article contains very few/no common Malay
# function words, it may be non-Malay or contain mixed-language content)
def malay_marker_ratio(text):
    words = str(text).lower().split()
    if len(words) == 0:
        return 0
    markers = sum(1 for w in words if w in MALAY_STOPWORDS)
    return markers / len(words)

df['malay_marker_ratio'] = df['news'].apply(malay_marker_ratio)
low_malay_signal = (df['malay_marker_ratio'] < 0.02).sum()
print(f"\n--- Language Consistency Check ---")
print(f"Articles with very low Malay function-word ratio (<2%): {low_malay_signal}")
print("(These may indicate non-Malay or mixed-language content requiring review.)")

# Label vs one-hot column consistency
label_matches_real = (df['label'] == df['real']).all()
label_matches_fake = (df['label'] != df['fake']).all()
print(f"\n--- Label Consistency Check ---")
print(f"'label' consistent with 'real' column: {label_matches_real}")
print(f"'label' consistent with 'fake' column: {label_matches_fake}")

# ============================================================
# 3.4.3.5 Dataset Assessment (raw values for write-up)
# ============================================================
print("\n" + "=" * 70)
print("3.4.3.5 DATASET ASSESSMENT SUMMARY (raw values for write-up)")
print("=" * 70)
print(f"""
Observations: {n_obs}
Class balance: Real {class_pct.get(1,0):.1f}% / Fake {class_pct.get(0,0):.1f}%
Duplicate rows: {dup_count} ({dup_count/n_obs*100:.2f}%)
Missing values (any column): {df.isnull().sum().sum()}
Empty documents: {empty_docs}
Possible encoding issues: {encoding_issues}
Articles with unusual special characters: {special_count}
Low Malay-signal articles: {low_malay_signal}
""")