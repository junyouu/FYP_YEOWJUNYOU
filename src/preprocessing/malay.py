"""Malay text preprocessing (Section 3.5.2.4-3.5.2.5).

Used both for Malay training data and for user claims at inference time.
Stemming uses PySastrawi (Indonesian stemmer, closest available for Malay).
"""
import re
from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

MALAY_STOPWORDS = set("""
yang di ke dari pada dan atau ini itu untuk dengan dalam adalah akan
telah tidak juga sebagai oleh kerana sudah ada bagi dia mereka kita
kami saya anda kamu nya tetapi kepada seperti hingga sehingga
selepas sebelum antara semua setiap beberapa lagi masih boleh mahu
dapat perlu harus jika kalau bahawa apabila ialah iaitu berikutan
""".split())

_stemmer = StemmerFactory().create_stemmer()
# PySastrawi stores its ~30k root-word dictionary as a Python list, so every
# lookup is a linear scan (~0.3 s per word). Swapping it for a set gives the
# same membership results with O(1) lookups (hundreds of times faster).
_dictionary = _stemmer.delegatedStemmer.dictionary
_dictionary.words = set(_dictionary.words)


@lru_cache(maxsize=None)
def stem(word: str) -> str:
    return _stemmer.stem(word)


def clean_text(text) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"[^\w\s]", " ", text)            # punctuation
    text = re.sub(r"[^a-z\s]", " ", text)           # special chars / numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text(text: str, use_stemming: bool = True) -> str:
    tokens = [w for w in text.split() if w not in MALAY_STOPWORDS]
    if use_stemming:
        tokens = [stem(w) for w in tokens]
    return " ".join(tokens)


def preprocess(text, use_stemming: bool = True) -> str:
    """Full pipeline for one raw string (article or user claim)."""
    return normalize_text(clean_text(text), use_stemming)


# ---------------------------------------------------------------- cleaned-corpus model (notebook 11)
# The Malay corpus is machine-translated English news: punctuation is gone, so links survive as words
# ("pic twitter com ifum31", "https www eonline com news ...") and "Follow Pam Key on Twitter @pamkeynen"
# became "ikuti kunci pam pada twitter pamkeynen". These are formatting boilerplate, the Malay equivalent of
# the English rules in src/preprocessing/english.py. Cited names ("polis gosip", "hollywoodlife") are content
# and are kept. preprocess() above is unchanged (original model).
SOURCE_STYLE_RULES = [
    (r"\bpic\s+twitter\s+com\s+\w+", " "),                                         # tweet links
    (r"\b(?:https?\s+)?www\s+\w+(?:\s+\w+)?\s+(?:com|net|org|co|my|gov)\b", " "),   # broken URLs
    (r"\bhttps?\s+\w+\s+(?:com|net|org|co|my|gov)\b", " "),
    (r"\b\w+\s+com\b", " "),                                                         # "<site> com"
    (r"\bikut(?:i)?\s+(?:\w+\s+){1,4}?pada\s+(?:twitter|facebook|instagram)(?:\s+\w+)?", " "),  # author trailers
    (r"\bsumber\s+link\b", " "),                                                     # "source link" trailer
]
SOURCE_STYLE_RULES = [(re.compile(p, re.IGNORECASE), r) for p, r in SOURCE_STYLE_RULES]


def remove_source_style(text) -> str:
    """Remove link / social-media boilerplate from (translated) Malay text."""
    text = str(text)
    for pattern, repl in SOURCE_STYLE_RULES:
        text = pattern.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess_clean(text, use_stemming: bool = True) -> str:
    """Preprocessing for the model trained on the cleaned corpus (notebook 11)."""
    return preprocess(remove_source_style(text), use_stemming)
