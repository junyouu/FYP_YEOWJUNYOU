"""Run the complete system on the end-to-end test set and save every article's raw signals.

    python scripts/evaluation/run_e2e.py            # live sources (results cached for 24 h)
    python scripts/evaluation/run_e2e.py --retrieval v2 --out reports/improvements/e2e_raw_v2.json
    python scripts/evaluation/run_e2e.py --retrieval v1 --no-factcheck --out ...   # the original setup

Options (notebook 12 compares the runs): --retrieval v1|v2 (src/retrieval/retriever.py), --no-factcheck
(ignore GOOGLE_FACTCHECK_API_KEY, as in the original run, which had no key), --out (output file).
Evaluation dataset (notebooks 14-15): --retrieval v2 --version v2 --set data/eval/evaluation_articles.csv
--exclude-source. (The saved Version 3 runs used --retrieval v3, i.e. v2 plus the debunk channel, which was removed;
their "main" channel is exactly v2's evidence.)
--exclude-source drops evidence published by the article's own outlet and headlines that copy the article's
headline, so a real news article is not "verified" by finding itself (applied after the cache).

Output: reports/e2e/e2e_raw_results.json, one record per article with the label, split, detected
language, classifier P, extracted claims and every matched evidence passage (NLI support,
credibility, similarity). Notebook 09 recomputes fusion from these signals, so tuning and
evaluation are repeatable without calling the sources again.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.pipeline import MisinformationPipeline  # noqa: E402
from src.retrieval.base import HttpClient  # noqa: E402
from src.retrieval.retriever import EvidenceRetriever  # noqa: E402
from src.retrieval.sources import default_sources  # noqa: E402

SET = ROOT / "data" / "eval" / "evaluation_articles.csv"   # was e2e_articles.csv (archived 2026-12-14)
OUT = ROOT / "reports" / "e2e" / "e2e_raw_results.json"


WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def _words(text):
    return {w.lower() for w in WORDS.findall(str(text)) if len(w) > 2}


class ExcludingRetriever(EvidenceRetriever):
    """Evaluation only: removes the article itself from its evidence (same outlet, or a copied headline)."""
    exclude_domain, exclude_headline = "", set()

    def _keep(self, e):
        if self.exclude_domain and (e.domain or "").endswith(self.exclude_domain):
            return False
        t = _words(e.title)
        if self.exclude_headline and t:
            if len(t & self.exclude_headline) / len(t | self.exclude_headline) >= 0.7:
                return False
        return True

    def retrieve(self, claim, lang, query=None):
        r = super().retrieve(claim, lang, query)
        r.evidence = [e for e in r.evidence if self._keep(e)]
        return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", default="v1", choices=["v1", "v2"])
    ap.add_argument("--version", default="v1", choices=["v1", "v2", "v3", "final"])
    ap.add_argument("--set", default=str(SET))
    ap.add_argument("--exclude-source", action="store_true")
    ap.add_argument("--no-factcheck", action="store_true")
    ap.add_argument("--min-interval", type=float, default=None, help="seconds between requests to one host")
    ap.add_argument("--retries", type=int, default=None, help="retries after HTTP 429 / 503")
    ap.add_argument("--timeout", type=float, default=30, help="seconds the retriever waits for one claim's sources")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)

    http = None
    if args.min_interval is not None or args.retries is not None:      # slower, more patient access for long runs
        kw = {k: v for k, v in [("min_interval_s", args.min_interval), ("max_retries", args.retries)] if v is not None}
        http = HttpClient(**kw)
    sources = default_sources(http, version=args.retrieval)
    if args.no_factcheck:
        sources = [s for s in sources if s.name != "google_factcheck"]
    df = pd.read_csv(args.set).fillna({"title": ""})
    # only retrieval varies between runs; the other components are recomputed offline (notebooks 12 / 15) on the
    # saved passages.
    retriever = (ExcludingRetriever if args.exclude_source else EvidenceRetriever)(sources, strategy=args.retrieval,
                                                                                   timeout_s=args.timeout)
    pipe = MisinformationPipeline(retriever=retriever, version=args.version)
    print(f"retrieval {args.retrieval}; sources: {[s.name for s in sources if s.enabled]}", flush=True)
    rows, t0 = [], time.time()
    for i, a in enumerate(df.itertuples(), 1):
        if args.exclude_source:
            src = str(getattr(a, "source", ""))
            retriever.exclude_domain = src if "." in src else ""
            retriever.exclude_headline = _words(a.title or " ".join(str(a.text).split()[:15]))
        r = pipe.verify(f"{a.title}\n{a.text}").to_dict()
        rows.append({"id": a.id, "lang": a.lang, "label": int(a.label), "split": a.split,
                     "subset": getattr(a, "subset", "authored"),
                     "detected_language": r["language"], "language_confidence": r["language_confidence"],
                     "p_real": r["classifier"]["p_real"] if r["classifier"] else None,
                     "claims": r["claims"],
                     "evidence": [{k: e[k] for k in ("claim", "source", "domain", "url", "title", "passage", "similarity",
                                                     "nli_label", "support", "credibility", "credibility_category",
                                                     "nli_scores", "lang")
                                  if k in e}
                                  for e in r["evidence"]],
                     "default_verdict": r["verdict"], "default_final_score": r["final_score"],
                     "source_status": r["source_status"], "timings_s": r["timings_s"]})
        print(f"[{i:3d}/{len(df)}] {a.id:12s} {r['language']} P={rows[-1]['p_real']} claims={len(r['claims'])} "
              f"evidence={len(r['evidence'])} -> {r['verdict']} ({r['timings_s']['total']:.1f}s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
