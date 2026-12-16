"""Re-run the figure check on a split of the evaluation set from saved evidence (notebook 26).

Same inputs as notebooks 24 (dev) and 25 (test): the saved evidence with clause readings plus the Malay evidence of
English articles, top 5 per claim; the pages of the closest credible matches come from the full-text cache. Applies
the current rules of src/nli/figures.py and writes one row per article:

    python scripts/evaluation/figure_check_rerun.py --split dev [--rules v1|v2] [--out ...]

--rules v1 = FIGURE_CHECK_PARAMS_V1 (notebook 26), v2 = FIGURE_CHECK_PARAMS (notebook 27, the default).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.claims.extractor import split_sentences
from src.config import FIGURE_CHECK_PARAMS, FIGURE_CHECK_PARAMS_V1, MATCH_TOP_K
from src.credibility.scorer import CredibilityScorer
from src.matching.semantic import SemanticMatcher
from src.nli.figures import check
from src.pipeline import MisinformationPipeline
from src.retrieval.fulltext import FullTextFetcher

SAVED = {"dev": (ROOT / "reports" / "v8" / "fulltext_dev.json", ROOT / "reports" / "v10" / "malay_search_dev.jsonl"),
         "test": (ROOT / "reports" / "v10" / "clauses_test.json", ROOT / "reports" / "v10" / "malay_search_test.jsonl")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--rules", choices=["v1", "v2"], default="v2")
    ap.add_argument("--out")
    args = ap.parse_args()
    folder = "v11" if args.rules == "v1" else "v12"
    out = Path(args.out or ROOT / "reports" / folder / f"figure_check_rerun_{args.split}.json")
    arts = pd.read_csv(ROOT / "data" / "eval" / "evaluation_articles.csv").fillna({"title": ""}).set_index("id")
    arts = arts[arts.split == args.split]
    ft_path, ms_path = SAVED[args.split]
    FT = {a["id"]: a for a in json.loads(ft_path.read_text(encoding="utf-8"))["articles"]}
    MS = {d["id"]: d for d in map(json.loads, ms_path.read_text(encoding="utf-8").splitlines())}
    assert set(FT) == set(arts.index)
    ms_rows = {(aid, c["claim"]): c["evidence"] for aid, d in MS.items() for c in d["claims"]}

    validate = MisinformationPipeline(version="v3").validate
    fc = FIGURE_CHECK_PARAMS_V1 if args.rules == "v1" else FIGURE_CHECK_PARAMS
    matcher, fetcher, scorer = SemanticMatcher(), FullTextFetcher(extractor=fc.get("page_extractor", "v1")), CredibilityScorer()
    rows = []
    for aid, a in arts.iterrows():
        groups = [sorted(c["evidence"] + ms_rows.get((aid, c["claim"]), []), key=lambda e: -e["similarity"])[:MATCH_TOP_K]
                  for c in FT[aid]["claims"]]
        cands = [{"url": e.get("url"), "similarity": e["similarity"], "domain": e.get("domain", ""),
                  "source": e.get("source", ""), "title": e.get("title", "")} for g in groups for e in g]
        r = check(split_sentences(validate(f"{a.title}\n{a.text}")), cands, fetcher.fetch, matcher.encode,
                  lambda d: scorer.score(d).score, fc)
        rows.append({"id": aid, "lang": a.lang, "label": int(a.label), **r})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "rules": args.rules, "params": fc, "articles": rows}, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    n_c = sum(bool(r["conflicts"]) for r in rows)
    print(f"{args.split}: {len(rows)} articles, page read for {sum(r['pages_read'] > 0 for r in rows)}, "
          f"conflict in {n_c}, match in {sum(bool(r['matches']) for r in rows)}")
    for r in rows:
        for c in r["conflicts"]:
            print("CONFLICT", r["id"], "label", r["label"], c["article_numbers"], "vs", c["source_numbers"], c["domain"])


if __name__ == "__main__":
    main()
