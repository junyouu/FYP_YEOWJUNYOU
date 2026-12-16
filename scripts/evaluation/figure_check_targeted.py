"""Targeted test of the figure check (2026-12-13 (b), notebook 26).

20 articles from trusted outlets (data/raw/rss_snapshot.json, 10 English and 10 Malay, none in the evaluation sets),
each verified twice by the final system: as published, and with ONE figure changed (a randomly chosen figure that is
not a year or date, multiplied by 1.5). The scenario is the one the check is built for: an article copied from a
trusted outlet, so its own page is allowed as evidence (unlike the evaluation runs, nothing is excluded).

Selection and edits are seeded (RANDOM_STATE) and fixed before any run; the figure-check rules were frozen first.
Writes one JSON line per article and version (resumable):

    python scripts/evaluation/figure_check_targeted.py [--out reports/v11/figure_check_targeted.jsonl]

Fresh batch for the revised rules (notebook 27): another seed, the first batch's articles excluded, ids "fc2-...":

    python scripts/evaluation/figure_check_targeted.py --seed 43 --prefix fc2         --exclude reports/v11/figure_check_targeted_articles.json --out reports/v12/figure_check_targeted.jsonl
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.claims.extractor import split_sentences
from src.config import MAX_ARTICLE_WORDS, MIN_ARTICLE_WORDS, RANDOM_STATE
from src.nli.figures import NUMBER, figures
from src.pipeline import MisinformationPipeline, count_words

PER_LANG = 10
FACTOR = 1.5


def candidates(exclude=()) -> list[dict]:
    rss = json.loads((ROOT / "data" / "raw" / "rss_snapshot.json").read_text(encoding="utf-8"))
    used = set(exclude)
    # (real_world_articles.csv, archived 2026-12-14, is contained in evaluation_articles.csv)
    used |= set(pd.read_csv(ROOT / "data" / "eval" / "evaluation_articles.csv").url.dropna())
    out = []
    for r in rss:
        if r["url"] in used:
            continue
        body = r["text"]
        text = f"{r['title']}\n{body}"
        if not MIN_ARTICLE_WORDS <= count_words(text) <= MAX_ARTICLE_WORDS:
            continue
        sents = [s for s in split_sentences(body) if s in body and body.count(s) == 1]
        editable = [s for s in sents if any(not f.is_date and f.value > 0 for f in figures(s))]
        if editable:
            out.append({**r, "text_full": text, "body": body, "editable": editable})
    return out


def change(sentence: str, rng: random.Random) -> tuple[str, str, str]:
    """One non-date figure of the sentence x FACTOR, written the same way (decimals, thousands commas, scale word)."""
    spots = [(m, f) for m, f in zip(NUMBER.finditer(sentence), figures(sentence)) if not f.is_date and f.value > 0]
    m, _ = rng.choice(spots)
    raw = m.group(1)
    v = float(raw.replace(",", "")) * FACTOR
    dec = len(raw.split(".")[1]) if "." in raw else 0
    new = f"{v:,.{dec}f}" if "," in raw else f"{v:.{dec}f}" if dec else str(int(v + 0.5))
    return sentence[:m.start(1)] + new + sentence[m.end(1):], m.group(0), new + sentence[m.end(1):m.end(0)]


def select(seed: int = RANDOM_STATE, exclude=(), prefix: str = "fc") -> list[dict]:
    rng = random.Random(seed)
    pool = candidates(exclude)
    rng.shuffle(pool)
    chosen = []
    for lang in ("en", "ms"):
        by_outlet = defaultdict(list)
        for r in pool:
            if r["lang"] == lang:
                by_outlet[r["outlet"]].append(r)
        outlets, picked = sorted(by_outlet), []
        while len(picked) < PER_LANG:                          # round robin over the outlets
            for o in outlets:
                if by_outlet[o] and len(picked) < PER_LANG:
                    picked.append(by_outlet[o].pop(0))
        for i, r in enumerate(picked):
            sent = rng.choice(r["editable"])
            new_sent, old_fig, new_fig = change(sent, rng)
            altered = r["text_full"].replace(sent, new_sent, 1)
            assert altered != r["text_full"]
            chosen.append({"id": f"{prefix}-{lang}-{i + 1:02d}", "lang": lang, "outlet": r["outlet"], "url": r["url"],
                           "title": r["title"], "original": r["text_full"], "altered": altered,
                           "sentence": sent, "altered_sentence": new_sent, "old_figure": old_fig, "new_figure": new_fig})
    return chosen


def summary(res) -> dict:
    fc = res.figure_check or {}
    return {"verdict": res.verdict, "final_score": res.final_score, "confidence": res.confidence,
            "score_before": (res.fusion.get("override") or {}).get("score_before", res.final_score),
            "figure_check": fc, "n_evidence": len(res.evidence),
            "evidence_domains": sorted({e.get("domain") or e.get("source") for e in res.evidence}),
            "candidates": [{k: e.get(k) for k in ("url", "similarity", "domain", "source", "title", "credibility")}
                           for e in res.evidence]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "v11" / "figure_check_targeted.jsonl"))
    ap.add_argument("--select-only", action="store_true", help="write the selection and edits, run nothing")
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument("--prefix", default="fc")
    ap.add_argument("--exclude", nargs="*", default=[], help="selection files of earlier batches (their URLs are skipped)")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    excluded = {a["url"] for f in args.exclude for a in json.loads(Path(f).read_text(encoding="utf-8"))}
    chosen = select(args.seed, excluded, args.prefix)
    assert not excluded & {a["url"] for a in chosen}
    (out.parent / "figure_check_targeted_articles.json").write_text(json.dumps(chosen, indent=1, ensure_ascii=False),
                                                                    encoding="utf-8")
    print(f"{len(chosen)} articles selected")
    if args.select_only:
        return
    done = set()
    if out.exists():
        done = {(d["id"], d["version"]) for d in map(json.loads, out.read_text(encoding="utf-8").splitlines())}

    pipe = MisinformationPipeline()
    for a in chosen:
        for version in ("original", "altered"):
            if (a["id"], version) in done:
                continue
            res = pipe.verify(a[version])
            row = {"id": a["id"], "version": version, "system": pipe.version, **summary(res)}
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fc = row["figure_check"]
            print(a["id"], version, res.verdict, res.final_score, fc.get("status"), f"{fc.get('pages_read')}/"
                  f"{fc.get('pages_tried')} pages", flush=True)


if __name__ == "__main__":
    main()
