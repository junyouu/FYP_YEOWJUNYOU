# ============================================================
# Language lexicons for the language detector
# ============================================================
# Builds the 30,000 most common words (by document frequency) of each language from the
# TRAINING splits only (WELFake title+text for English, Malay 'rejoined' text for Malay).
# The detector uses words that appear in only one of the two lists as a vocabulary vote,
# which helps on short claims where character n-gram detectors are unreliable.
# The test splits stay unseen, so notebook 07 can evaluate the detector on them.
#
# Run from the project root:  python scripts/preprocessing/build_language_lexicons.py

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import DATA_PROCESSED

TOP_N = 30_000
OUT = ROOT / "src" / "language" / "lexicons"
WORD = re.compile(r"[a-z]+")


def doc_freq(texts) -> Counter:
    df = Counter()
    for t in texts:
        df.update(set(w for w in WORD.findall(str(t).lower()) if len(w) > 1))
    return df


def main():
    en = pd.read_csv(DATA_PROCESSED / "welfake_preprocessed.csv", usecols=["title", "text", "split"])
    en = en[en.split == "train"]
    ms = pd.read_csv(DATA_PROCESSED / "malay_preprocessed.csv", usecols=["rejoined", "split"])
    ms = ms[ms.split == "train"]

    OUT.mkdir(parents=True, exist_ok=True)
    for lang, texts in [("en", en.title.fillna("") + " " + en.text.fillna("")), ("ms", ms.rejoined)]:
        words = [w for w, _ in doc_freq(texts).most_common(TOP_N)]
        (OUT / f"{lang}.txt").write_text("\n".join(words), encoding="utf-8")
        print(f"{lang}: {len(texts):,} training documents -> {len(words):,} words -> {OUT / f'{lang}.txt'}")


if __name__ == "__main__":
    main()
