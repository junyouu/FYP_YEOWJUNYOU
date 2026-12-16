"""Fetch article-length text in many languages from Wikipedia, for the language-detection evaluation.

Saves data/eval/language_wiki_samples.csv (lang, title, text). Run once; notebook 07 reads the file,
so the evaluation is repeatable without network access.

    python scripts/evaluation/fetch_language_samples.py
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import HTTP_USER_AGENT  # noqa: E402

# en/ms: in scope (different domain from the training news). The rest must be rejected; id, jv and su are
# the hardest because they share much vocabulary with Malay.
LANGS = ["en", "ms", "id", "jv", "su", "tl", "vi", "zh", "ta", "es", "fr", "de", "it", "pt", "nl"]
PER_LANG = 40
MIN_WORDS = 50
OUT = ROOT / "data" / "eval" / "language_wiki_samples.csv"


def fetch(lang: str, n: int) -> list[dict]:
    rows, seen, session = [], set(), requests.Session()
    session.headers["User-Agent"] = HTTP_USER_AGENT
    for _ in range(30):
        if len(rows) >= n:
            break
        for attempt in range(6):                      # Wikipedia rate-limits bursts: back off on HTTP 429
            r = session.get(f"https://{lang}.wikipedia.org/w/api.php", timeout=20, params={
                "action": "query", "format": "json", "generator": "random", "grnnamespace": 0, "grnlimit": 20,
                "prop": "extracts", "explaintext": 1, "exintro": 1, "exlimit": 20})
            if r.status_code != 429:
                break
            time.sleep(10 * (attempt + 1))
        r.raise_for_status()
        for page in r.json().get("query", {}).get("pages", {}).values():
            text = " ".join(page.get("extract", "").split())
            # word count by spaces does not work for Chinese; use characters / 2 as a rough equivalent
            size = len(text) / 2 if lang == "zh" else len(text.split())
            if page["title"] not in seen and size >= MIN_WORDS:
                seen.add(page["title"])
                rows.append({"lang": lang, "title": page["title"], "text": text})
        time.sleep(2)
    return rows[:n]


def main():
    rows = []
    for lang in LANGS:
        got = fetch(lang, PER_LANG)
        print(f"{lang}: {len(got)} articles")
        rows.extend(got)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
