# ============================================================
# 3.4.2 WELFake Dataset Analysis
# ============================================================
# Run this in Jupyter / Google Colab.
# Requires: pandas, matplotlib, wordcloud, nltk, scikit-learn
# pip install pandas matplotlib wordcloud nltk scikit-learn
 
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.config import DATA_RAW, DATA_PROCESSED, FIGURES
import re
import string
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer
import nltk
from nltk.corpus import stopwords
 
nltk.download('stopwords', quiet=True)
STOPWORDS = set(stopwords.words('english'))
 
pd.set_option('display.max_columns', None)
 
# ============================================================
# Load dataset
# ============================================================
df = pd.read_csv(DATA_RAW / 'WELFake_Dataset.csv')
# Raw WELFake uses 1 = fake, 0 = real (verified, see PROGRESS.md).
# Remap to the project convention 1 = real, 0 = fake.
df['label'] = 1 - df['label']
 
# Capture TRUE missing-value counts before any fillna is applied
# (used later in 3.4.2.4 Data Quality Assessment)
missing_values_raw = df.isnull().sum()
 
df['title'] = df['title'].fillna('')
df['text'] = df['text'].fillna('')
 
print("=" * 70)
print("3.4.2.1 DATASET STRUCTURE AND VARIABLES")
print("=" * 70)
 
print("\n--- Columns / Attributes ---")
print(df.columns.tolist())
 
print("\n--- Data Types ---")
print(df.dtypes)
 
print("\n--- First 5 Records ---")
print(df.head())
 
print("""
--- Variable Descriptions ---
Unnamed: 0 : Row index carried over from the original CSV export (not a
             meaningful feature; will be dropped during pre-processing).
title      : Headline of the news article (free text).
text       : Full body content of the news article (free text).
label      : TARGET VARIABLE. Binary integer: 1 = Real news, 0 = Fake news.
 
Selected features for modelling: 'title' and 'text' (combined or used
separately as the textual input); 'label' is the target/output variable.
""")
 
# ============================================================
# 3.4.2.2 Descriptive Statistics
# ============================================================
print("=" * 70)
print("3.4.2.2 DESCRIPTIVE STATISTICS")
print("=" * 70)
 
n_obs, n_vars = df.shape
print(f"\nNumber of observations: {n_obs}")
print(f"Number of variables: {n_vars}")
 
print("\n--- Class Distribution ---")
class_counts = df['label'].value_counts()
class_pct = df['label'].value_counts(normalize=True) * 100
print(pd.DataFrame({'Count': class_counts, 'Percentage (%)': class_pct.round(2)}))
 
# Article length (word count & character count)
df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
df['char_count'] = df['text'].apply(lambda x: len(str(x)))
 
print("\n--- Article Length Statistics (Word Count) ---")
print(df['word_count'].describe())
 
print("\n--- Article Length Statistics (Character Count) ---")
print(df['char_count'].describe())
 
# Vocabulary statistics (computed incrementally to avoid holding the
# entire corpus as one giant string/list in memory)
total_tokens = 0
vocab = set()
for txt in df['text']:
    words = str(txt).lower().split()
    total_tokens += len(words)
    vocab.update(words)
 
print(f"\n--- Vocabulary Statistics ---")
print(f"Total word tokens (all articles combined): {total_tokens}")
print(f"Unique vocabulary size: {len(vocab)}")
print(f"Average vocabulary richness (unique/total): {len(vocab)/total_tokens:.4f}")
 
# ============================================================
# 3.4.2.3 Exploratory Data Analysis
# ============================================================
print("\n" + "=" * 70)
print("3.4.2.3 EXPLORATORY DATA ANALYSIS")
print("=" * 70)
 
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
 
# Fake vs Real class distribution
df['label'].map({1: 'Real', 0: 'Fake'}).value_counts().plot(
    kind='bar', ax=axes[0, 0], color=['#4C72B0', '#DD8452'])
axes[0, 0].set_title('Fake vs Real Class Distribution')
axes[0, 0].set_xlabel('Class'); axes[0, 0].set_ylabel('Count')
axes[0, 0].tick_params(axis='x', rotation=0)
 
# Word count distribution (word count, clipped for readability)
axes[0, 1].hist(df[df['word_count'] < 3000]['word_count'], bins=50, color='#4C72B0')
axes[0, 1].set_title('Article Length Distribution (Word Count, <3000)')
axes[0, 1].set_xlabel('Word Count'); axes[0, 1].set_ylabel('Frequency')
 
# Word count distribution by class
axes[1, 0].hist(df[(df['label'] == 1) & (df['word_count'] < 3000)]['word_count'],
                 bins=50, alpha=0.6, label='Real', color='#4C72B0')
axes[1, 0].hist(df[(df['label'] == 0) & (df['word_count'] < 3000)]['word_count'],
                 bins=50, alpha=0.6, label='Fake', color='#DD8452')
axes[1, 0].set_title('Word Count Distribution by Class')
axes[1, 0].set_xlabel('Word Count'); axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()
 
# Character count distribution
axes[1, 1].hist(df[df['char_count'] < 20000]['char_count'], bins=50, color='#55A868')
axes[1, 1].set_title('Character Count Distribution (<20000)')
axes[1, 1].set_xlabel('Character Count'); axes[1, 1].set_ylabel('Frequency')
 
plt.tight_layout()
plt.savefig(FIGURES / 'welfake_eda_distributions.png', dpi=150)
plt.show()
print("\nSaved: welfake_eda_distributions.png")
 
# --- Text cleaning helper (used only for word cloud / frequency analysis,
#     NOT a substitute for the formal pre-processing pipeline in 3.4.2.4/3.5) ---
def simple_clean(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)          # URLs
    text = re.sub(r'<.*?>', ' ', text)                       # HTML tags
    text = re.sub(r'[^a-z\s]', ' ', text)                    # non-alphabetic
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return tokens
 
sample_df = df.sample(n=min(10000, len(df)), random_state=42)  # sample for speed
sample_tokens = sample_df['text'].apply(simple_clean)
all_tokens_flat = [tok for tokens in sample_tokens for tok in tokens]
 
# Word Cloud
wc = WordCloud(width=1000, height=500, background_color='white',
                max_words=150).generate(' '.join(all_tokens_flat))
plt.figure(figsize=(12, 6))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title('WELFake Word Cloud (sampled articles, stopwords removed)')
plt.savefig(FIGURES / 'welfake_wordcloud.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: welfake_wordcloud.png")
 
# Top 20 frequent words
word_freq = Counter(all_tokens_flat)
top20 = word_freq.most_common(20)
print("\n--- Top 20 Frequent Words ---")
for word, freq in top20:
    print(f"{word:15s} {freq}")
 
plt.figure(figsize=(10, 6))
words, freqs = zip(*top20)
plt.barh(words[::-1], freqs[::-1], color='#4C72B0')
plt.title('Top 20 Frequent Words')
plt.xlabel('Frequency')
plt.tight_layout()
plt.savefig(FIGURES / 'welfake_top20_words.png', dpi=150)
plt.show()
print("Saved: welfake_top20_words.png")
 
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
# 3.4.2.4 Data Quality Assessment
# ============================================================
print("\n" + "=" * 70)
print("3.4.2.4 DATA QUALITY ASSESSMENT")
print("=" * 70)
 
# Missing values (true counts, captured before fillna was applied)
print("\n--- Missing Values ---")
print(missing_values_raw)
 
# Duplicate records
dup_count = df.duplicated(subset=['title', 'text']).sum()
print(f"\n--- Duplicate Records (title + text) ---\n{dup_count}")
 
# Empty documents
empty_docs = (df['word_count'] == 0).sum()
print(f"\n--- Empty Documents (0 words) ---\n{empty_docs}")
 
# HTML tags
html_pattern = re.compile(r'<[^>]+>')
html_count = df['text'].apply(lambda x: bool(html_pattern.search(str(x)))).sum()
print(f"\n--- Articles Containing HTML Tags ---\n{html_count}")
 
# URLs
url_pattern = re.compile(r'http\S+|www\.\S+')
url_count = df['text'].apply(lambda x: bool(url_pattern.search(str(x)))).sum()
print(f"\n--- Articles Containing URLs ---\n{url_count}")
 
# Special characters (non-alphanumeric, non-standard punctuation)
special_pattern = re.compile(r'[^a-zA-Z0-9\s.,!?\'"-]')
special_count = df['text'].apply(lambda x: bool(special_pattern.search(str(x)))).sum()
print(f"\n--- Articles Containing Unusual Special Characters ---\n{special_count}")
 
# Data consistency: label values only 0/1
valid_labels = df['label'].isin([0, 1]).all()
print(f"\n--- Label Consistency (only 0/1 present) ---\n{valid_labels}")
 
# ============================================================
# 3.4.2.5 Dataset Assessment (auto-generated summary values
# to support manual write-up of key findings / strengths / limitations)
# ============================================================
print("\n" + "=" * 70)
print("3.4.2.5 DATASET ASSESSMENT SUMMARY (raw values for write-up)")
print("=" * 70)
print(f"""
Observations: {n_obs}
Class balance: Real {class_pct.get(1,0):.1f}% / Fake {class_pct.get(0,0):.1f}%
Duplicate rows: {dup_count} ({dup_count/n_obs*100:.2f}%)
Missing text: {missing_values_raw['text']} | Missing title: {missing_values_raw['title']}
Empty documents: {empty_docs}
Articles with HTML tags: {html_count}
Articles with URLs: {url_count}
Articles with unusual special characters: {special_count}
""")