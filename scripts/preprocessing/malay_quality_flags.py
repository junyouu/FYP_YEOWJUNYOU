"""Data-quality flags for every row of the Malay corpus (used by notebook 11).

    python scripts/preprocessing/malay_quality_flags.py

The Malay dataset is machine-translated news. This script does NOT change the corpus; it writes one
row of flags per article to data/processed/malay_quality_flags.csv:

    n_words            words in the (lower-cased) translated text
    detected_language  the system's language detector (en / ms / other)
    language_conf      its confidence
    malay_coverage     share of words found in the Malay vocabulary
    indonesian_words   Indonesian-only words found
    dup_key            first 25 words: rows sharing it are near-duplicates

Language detection takes ~50 ms per article, so rows are processed in parallel.
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED  # noqa: E402

OUT = DATA_PROCESSED / "malay_quality_flags.csv"


def flags(text):
    from src.language.detector import detect_language, malay_relative_signals
    text = str(text)
    det = detect_language(text)
    sig = malay_relative_signals(text)
    return det.lang, round(det.confidence, 4), sig["malay_vocabulary_coverage"], sig["indonesian_only_words"]


def main():
    df = pd.read_csv(DATA_PROCESSED / "malay_preprocessed.csv").fillna("")
    t = time.time()
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        rows = pool.map(flags, df["rejoined"].tolist(), chunksize=200)
    out = pd.DataFrame(rows, columns=["detected_language", "language_conf", "malay_coverage", "indonesian_words"])
    out.insert(0, "row", range(len(df)))
    out.insert(1, "label", df["label"].values)
    out.insert(2, "split", df["split"].values)
    out.insert(3, "n_words", df["rejoined"].str.split().str.len().values)
    out["dup_key"] = df["rejoined"].str.split().str[:25].str.join(" ").values
    out.to_csv(OUT, index=False)
    print(f"saved {OUT} ({len(out)} rows) in {(time.time() - t) / 60:.1f} min")
    print(out.detected_language.value_counts())


if __name__ == "__main__":
    main()
