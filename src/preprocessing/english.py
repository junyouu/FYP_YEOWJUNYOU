"""English text preprocessing (Section 3.5.1.4-3.5.1.5).

Used both for WELFake training data and for user claims at inference time,
so the classifier always sees text processed the same way.
"""
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for _res, _pkg in [("corpora/stopwords", "stopwords"), ("corpora/wordnet", "wordnet"),
                   ("corpora/omw-1.4", "omw-1.4")]:
    try:
        nltk.data.find(_res)
    except LookupError:
        nltk.download(_pkg, quiet=True)

STOPWORDS = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=None)
def _lemmatize(word: str) -> str:
    return _lemmatizer.lemmatize(word)


def clean_text(text) -> str:
    text = str(text)
    text = re.sub(r"<.*?>", " ", text)              # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)    # URLs
    text = re.sub(r"[^a-zA-Z\s]", " ", text)         # special chars, numbers, punctuation
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text(text: str) -> str:
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(_lemmatize(w) for w in tokens)


def preprocess(text) -> str:
    """Full pipeline for one raw string (title + text, or a user claim)."""
    return normalize_text(clean_text(text))


# ---------------------------------------------------------------- source-style removal (improved model)
# WELFake's real news is mostly Reuters wire copy, so the original model learned formatting (datelines,
# wire credits, image credits, tweet embeds, blog tags) instead of content (notebook 10). The improved
# English model is trained on text with that boilerplate removed. The rules run on the RAW text, before
# preprocess(), which strips the punctuation the patterns rely on. Publisher names an article *cites*
# ("Breitbart reported...") are content and are kept. preprocess() above is unchanged (original model).
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
RULES = [
    (r"^[^\n]{0,80}?\((?:Reuters|AP|AFP)\)\s*[-–—]+\s*", ""),                              # dateline at the start
    (r"(?m)^\s*[A-Z][A-Za-z .,/'-]{1,60}\((?:Reuters|AP|AFP)\)\s*[-–—]+\s*", ""),           # dateline after the title
    (r"\((?:Reporting|Writing|Editing|Additional reporting)[^)]{0,300}\)", " "),           # wire trailer
    (r"\b(?:Thomson )?Reuters(?:/[A-Z][\w .'-]{1,40})?\b|\bREUTERS(?:/[\w .'-]{1,40})?", " "),
    (r"\((?:Reuters|AP|AFP)\)", " "),
    (r"(?i)featured image[^.\n]{0,120}", " "),
    (r"(?i)\b(?:photo|image|screenshot|screen capture|photo credit)s?\s*(?:by|via|:|credit:?)[^.\n]{0,100}", " "),
    (r"(?i)getty images?", " "),
    (r"[—–-]\s*[^\n()]{1,60}\(@\w+\)\s*" + MONTH + r"\s+\d{1,2},\s*\d{4}", " "),        # tweet signature line
    (r"(?:https?://)?(?:pic\.)?twitter\.com/\S+", " "),
    (r"(?<!\w)@\w{2,}", " "),
    (r"[\[(](?:VIDEO|Video|video|WATCH|Watch|IMAGES?|Images?|PHOTOS?)[\])]", " "),
    (r"\b(?:WATCH|BREAKING|UPDATE|EXCLUSIVE):", " "),
    (r"(?i)read more:[^\n]{0,150}", " "),
    (r"(?i)\bh/t\b[^\n]{0,80}", " "),
    (r"21st Century Wire(?: says)?", " "),
    (r"(?i)\bfollow [^.\n]{1,60}? on (?:twitter|facebook|instagram)\b[^.\n]{0,40}", " "),   # author trailers
    (r"pic\.\s*twitter\.?\S*", " "),                       # tweet links, also WELFake's broken "pic. twitter."
]
RULES = [(re.compile(p), r) for p, r in RULES]


def remove_source_style(text) -> str:
    """Remove wire-service / blog formatting boilerplate from raw English text (notebook 10)."""
    text = str(text)
    for pattern, repl in RULES:
        text = pattern.sub(repl, text)
    return re.sub(r"[ \t]+", " ", text).strip()


def preprocess_styleless(text) -> str:
    """Preprocessing for the improved (style-removed) English model: remove_source_style, then preprocess."""
    return preprocess(remove_source_style(text))
