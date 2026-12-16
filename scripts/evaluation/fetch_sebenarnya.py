"""Download the public Sebenarnya.my archive (all posts) to data/raw/sebenarnya_posts.json (Version 4 data work).

    python scripts/evaluation/fetch_sebenarnya.py

Sebenarnya.my is the Malaysian government's fact-checking portal (MCMC). It runs WordPress, and its public REST API
(/wp-json/wp/v2/posts) returns every post with its title, date, categories and HTML content. The posts are fetched
100 at a time, at least 3 s apart, with the project's generic User-Agent. build_real_world_set.py reads this
snapshot; it does not go online itself.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.retrieval.base import HttpClient  # noqa: E402

API = "https://sebenarnya.my/wp-json/wp/v2/posts"
OUT = ROOT / "data" / "raw" / "sebenarnya_posts.json"
FIELDS = "id,date,link,title,content,categories"


def main():
    http = HttpClient(min_interval_s=3.0, timeout=60)
    first = http.get(API, params={"per_page": 100, "page": 1, "_fields": FIELDS})
    pages = int(first.headers.get("X-WP-TotalPages", 1))
    posts = first.json()
    for page in range(2, pages + 1):
        posts += http.get_json(API, params={"per_page": 100, "page": page, "_fields": FIELDS})
        print(f"  page {page}/{pages}: {len(posts)} posts", flush=True)
    rows = [{"id": p["id"], "date": p["date"], "link": p["link"], "title": p["title"]["rendered"],
             "categories": p.get("categories", []), "html": p["content"]["rendered"]} for p in posts]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {OUT}: {len(rows)} posts")


if __name__ == "__main__":
    main()
