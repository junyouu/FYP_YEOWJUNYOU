"""Build api/static/examples.json: the one-click example articles on the dashboard.

Four articles from the evaluation dataset (data/eval/evaluation_articles.csv), one per language x label, chosen for
the presentation (2026-12-13) and checked live with the final system (then named malay_hoax_clauses_plus):
  English True   en-news-14  English (Malay Mail) and Malay (Sinar Harian, Utusan Malaysia) reports support it
  English False  pf-fake-56  English sources (Smithsonian, History.com) contradict it
  Malay True     ms-news-14  Malay (Harian Metro, RTM, Astro Awani) and English (Malay Mail, NST) reports support it
  Malay False    ms-hoax-04  a hoax debunked by Sebenarnya.my (answered correctly live, 2026-12-08)
English claims are searched in Malay only in the final system. No Malay hoax with an English debunk was found,
so the Malay False example is a plain one. A live result can change because the evidence found online changes.
(Until 2026-12-13 the four examples were picked automatically from correctly answered test articles.)

Run from the project root:  python scripts/build_dashboard_examples.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARTICLES = ROOT / "data" / "eval" / "evaluation_articles.csv"
OUT = ROOT / "api" / "static" / "examples.json"

SOURCE_NOTE = {"my_en_news": "published Malaysian English news", "my_ms_news": "published Malaysian Malay news",
               "politifact": "rated fake by PolitiFact, FakeNewsNet dataset", "sebenarnya": "hoax debunked by Sebenarnya.my"}

# (id, button name, note shown above the result)
EXAMPLES = [
    ("en-news-14", "English True",
     "An English article (Malay Mail). English (Malay Mail) and Malay reports (Sinar Harian, Utusan Malaysia) support "
     "it; its claims are translated into Malay and searched in Malay too."),
    ("pf-fake-56", "English False",
     "A fake English article rated by PolitiFact. English sources (Smithsonian, History.com) contradict it; its claims "
     "are also searched in Malay."),
    ("ms-news-14", "Malay True",
     "A Malay article (FMT Bahasa). Malay reports (Harian Metro, RTM, Astro Awani) and English reports (Malay Mail, NST) "
     "support it; its claims are translated into English and searched in English too."),
    ("ms-hoax-04", "Malay False",
     "A Malay hoax debunked by Sebenarnya.my."),
]


def main():
    arts = pd.read_csv(ARTICLES).set_index("id")
    out = []
    for aid, name, note in EXAMPLES:
        r = arts.loc[aid]
        has_title = isinstance(r.title, str) and r.title.strip() != ""
        title = r.title.strip() if has_title else " ".join(r.text.split()[:12]) + "…"   # some PolitiFact items have none
        out.append({"id": aid, "name": name, "lang": r.lang, "label": "Real" if r.label == 1 else "Fake",
                    "source": SOURCE_NOTE[r.subset], "url": r.url if isinstance(r.url, str) else "",
                    "title": title, "n_words": int(r.n_words),
                    "article": f"{r.title.strip()}\n{r.text}" if has_title else r.text, "note": note})
        print(f"{name:14s} {aid:12s} {int(r.n_words):4d} words  {title[:70]}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
