"""Build the real-world evaluation set (data/eval/real_world_articles.csv) - Version 3 work.

    python scripts/evaluation/build_real_world_set.py            # uses the saved RSS snapshot if it exists
    python scripts/evaluation/build_real_world_set.py --refresh  # fetch the RSS feeds again

The first end-to-end set (data/eval/e2e_articles.csv) was written for the evaluation. This set contains only text
published by others:

  politifact   English real and fake articles from FakeNewsNet's PolitiFact part (Shu et al., 2020), labelled by
               PolitiFact fact-checks; Hugging Face mirror LittleFish-Coder/Fake_News_PolitiFact (Apache-2.0).
               Its labels are 0 = real, 1 = fake and are remapped to the project's 1 = real.
  my_en_news   real English news from Malaysian outlets (FMT, Malay Mail, NST), from their RSS feeds
  my_ms_news   real Malay news from Malaysian outlets (FMT Bahasa, Berita Harian, Harian Metro, Sinar Harian,
               Kosmo, Utusan), from their RSS feeds

No source of real Malay FAKE articles was found (fact-checkers publish the explanation, not the hoax text), so the
Malay fake articles of the first set remain the only Malay fakes. The texts are stored for this private academic
evaluation only; each row keeps its source URL.

Filters: 80-1,500 words, detected language must match, boilerplate pages removed, near-duplicates removed.
Split: dev / test 50/50, stratified by subset and label (seed 42).
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import RANDOM_STATE  # noqa: E402
from src.credibility.domains import hostname  # noqa: E402
from src.language.detector import detect_language  # noqa: E402
from src.pipeline import count_words  # noqa: E402
from src.retrieval.base import HttpClient  # noqa: E402
from src.retrieval.sources import strip_html  # noqa: E402

OUT = ROOT / "data" / "eval" / "real_world_articles.csv"
SNAPSHOT = ROOT / "data" / "raw" / "rss_snapshot.json"
POLITIFACT = ROOT / "data" / "raw" / "politifact" / "data"
FEEDS = {
    "en": {"freemalaysiatoday.com": "https://www.freemalaysiatoday.com/category/nation/feed/",
           "malaymail.com": "https://www.malaymail.com/feed/rss/malaysia",
           "nst.com.my": "https://www.nst.com.my/feed"},
    "ms": {"freemalaysiatoday.com": "https://www.freemalaysiatoday.com/category/bahasa/tempatan/feed/",
           "bharian.com.my": "https://www.bharian.com.my/feed", "hmetro.com.my": "https://www.hmetro.com.my/feed",
           "sinarharian.com.my": "https://www.sinarharian.com.my/rssFeed/211", "kosmo.com.my": "https://www.kosmo.com.my/feed/",
           "utusan.com.my": "https://www.utusan.com.my/feed/"},
}
SIZES = {"politifact": (60, 60), "my_en_news": 50, "my_ms_news": 75}      # (real, fake) or real only
MIN_WORDS, MAX_WORDS = 80, 1500
JUNK = re.compile(r"(?i)findarticles|email this page|javascript|cookies? policy|page not found|404|subscribe to our|"
                  r"sign up for|all rights reserved|log ?in to|404 error|access denied")
CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"


def clean(text):
    text = re.sub(r"[ \t\r\f\v]+", " ", str(text))
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def key(text):
    return " ".join(re.findall(r"[^\W\d_]+", text.lower())[:25])


def fetch_feeds():
    http, rows = HttpClient(), []
    for lang, feeds in FEEDS.items():
        for outlet, url in feeds.items():
            try:
                root = ET.fromstring(http.get_bytes(url))
            except Exception as e:                                      # one dead feed should not stop the build
                print(f"  {outlet} ({lang}) failed: {type(e).__name__}")
                continue
            for it in root.iter("item"):
                full = it.find(CONTENT)
                body = strip_html(full.text if full is not None and full.text else it.findtext("description") or "")
                rows.append({"lang": lang, "outlet": outlet, "title": strip_html(it.findtext("title") or ""), "text": body,
                             "url": (it.findtext("link") or "").strip(), "published": (it.findtext("pubDate") or "").strip()})
            print(f"  {outlet} ({lang}): {sum(r['outlet'] == outlet and r['lang'] == lang for r in rows)} items")
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def usable(title, text, lang):
    full = f"{title}\n{text}".strip()
    n = count_words(full)
    return MIN_WORDS <= n <= MAX_WORDS and not JUNK.search(full[:600]) and detect_language(full).lang == lang, n


def balanced_sample(df, n, by, seed):
    """n rows spread as evenly as possible over the values of column `by`."""
    groups = [g.sample(frac=1, random_state=seed) for _, g in df.groupby(by)]
    out, i = [], 0
    while len(out) < n and any(i < len(g) for g in groups):
        out += [g.iloc[i] for g in groups if i < len(g)]
        i += 1
    return pd.DataFrame(out[:n])


def main(refresh=False):
    print("RSS feeds:")
    rss = json.loads(SNAPSHOT.read_text(encoding="utf-8")) if SNAPSHOT.exists() and not refresh else fetch_feeds()
    rows = []

    # PolitiFact (English, real + fake)
    pf = pd.concat([pd.read_parquet(f, columns=["text", "label"]) for f in sorted(POLITIFACT.glob("*.parquet"))])
    pf["label"] = 1 - pf["label"]                                       # dataset: 0 real / 1 fake -> project: 1 real
    pf["text"] = pf.text.map(clean)
    pf = pf[~pf.text.map(key).duplicated()]
    ok = pf.text.map(lambda t: usable("", t, "en"))
    pf = pf[ok.str[0]].assign(n_words=ok[ok.str[0]].str[1])
    n_real, n_fake = SIZES["politifact"]
    for label, n in [(1, n_real), (0, n_fake)]:
        part = pf[pf.label == label].sample(n, random_state=RANDOM_STATE)
        for i, r in enumerate(part.itertuples(), 1):
            rows.append({"id": f"pf-{'real' if label else 'fake'}-{i:02d}", "subset": "politifact", "lang": "en",
                         "label": label, "title": "", "text": r.text, "n_words": r.n_words,
                         "source": "PolitiFact via FakeNewsNet", "url": "",
                         "basis": f"PolitiFact fact-check label ({'real' if label else 'fake'}), FakeNewsNet dataset"})

    # Malaysian news (real only)
    news = pd.DataFrame(rss)
    news["title"], news["text"] = news.title.map(clean), news.text.map(clean)
    news = news[~(news.title + " " + news.text).map(key).duplicated()]
    ok = news.apply(lambda r: usable(r.title, r.text, r.lang), axis=1)
    news = news[ok.str[0]].assign(n_words=ok[ok.str[0]].str[1])
    for subset, lang in [("my_en_news", "en"), ("my_ms_news", "ms")]:
        part = balanced_sample(news[news.lang == lang], SIZES[subset], "outlet", RANDOM_STATE)
        for i, r in enumerate(part.itertuples(), 1):
            rows.append({"id": f"{lang}-news-{i:02d}", "subset": subset, "lang": lang, "label": 1, "title": r.title,
                         "text": r.text, "n_words": r.n_words, "source": r.outlet, "url": r.url,
                         "basis": f"published by {r.outlet} ({r.published[:16]})"})

    df = pd.DataFrame(rows)
    df["split"] = "test"
    for _, g in df.groupby(["subset", "label"]):
        dev = g.sample(frac=0.5, random_state=RANDOM_STATE).index
        df.loc[dev, "split"] = "dev"
    df = df[["id", "subset", "lang", "label", "split", "title", "text", "n_words", "source", "url", "basis"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"saved {OUT}: {len(df)} articles")
    print(df.groupby(["subset", "lang", "label", "split"]).size().unstack())
    print(df.groupby("source").size().to_string())


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)
