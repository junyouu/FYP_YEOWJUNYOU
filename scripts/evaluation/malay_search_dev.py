"""Dev-set data for the final system ("malay_hoax_clauses_plus" until 2026-12-14; notebook 24): Malay evidence for the English dev articles.

The plus version also searches the Malay sources for English claims (retriever both_ways: claim translated en -> ms
with NLLB, then Sebenarnya.my, Malay Wikipedia, Google News in Malay and Google Fact Check). The saved evaluation
runs (reports/v3 + reports/v4) have no such evidence, so this script retrieves it for the saved claims of the 110
English dev articles (the test set is not read), with the evaluation runner's rule (scripts/evaluation/run_e2e.py
--exclude-source): evidence from the article's own outlet and headlines that copy the article's headline are dropped.
Each claim keeps its 5 closest Malay passages (the matcher's top_k); notebook 24 merges them with the saved English
passages and keeps the top 5 of both, as the live pipeline does. NLI uses the "clauses" readings.

Run: python -m scripts.evaluation.malay_search_dev         Output: reports/v10/malay_search_dev.jsonl (resumable)
Test set (notebook 25, scored once with the dev-tuned settings):
     python -m scripts.evaluation.malay_search_dev --split test --out reports/v10/malay_search_test.jsonl
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.evaluation.run_e2e import ExcludingRetriever, _words  # noqa: E402
from src.config import NLI_VERSIONS  # noqa: E402
from src.credibility.scorer import CredibilityScorer  # noqa: E402
from src.matching.semantic import SemanticMatcher  # noqa: E402
from src.nli.verifier import NLIVerifier, verify_readings  # noqa: E402
from src.retrieval.query import build_query  # noqa: E402
from src.retrieval.sources import default_sources  # noqa: E402
from src.retrieval.translate import ClaimTranslator  # noqa: E402

OUT = ROOT / "reports" / "v10" / "malay_search_dev.jsonl"
RUNS = [ROOT / "reports" / "v3" / "raw_real_world_v3.json", ROOT / "reports" / "v4" / "raw_new_v4.json"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    out_path = args.out if args.out.is_absolute() else ROOT / args.out
    run = {r["id"]: r for p in RUNS for r in json.loads(p.read_text(encoding="utf-8"))}
    arts = pd.read_csv(ROOT / "data" / "eval" / "evaluation_articles.csv").fillna({"title": ""}).set_index("id")
    ids = list(arts.index[(arts.split == args.split) & (arts.lang == "en")])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = ({json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines()}
            if out_path.exists() else set())

    sources = [s for s in default_sources(version="v2") if s.supports("ms")]
    retriever = ExcludingRetriever(sources, strategy="v2")
    translator, matcher, scorer = ClaimTranslator(), SemanticMatcher(), CredibilityScorer()
    spec = NLI_VERSIONS["clauses"]
    nli = NLIVerifier(spec["model"], spec["tokenizer"])
    print("Malay sources:", [s.name for s in sources if s.enabled], "| already done:", len(done), flush=True)

    t0 = time.time()
    for n, aid in enumerate(ids, 1):
        if aid in done:
            continue
        a = arts.loc[aid]
        src = str(a.source)
        retriever.exclude_domain = src if "." in src else ""
        retriever.exclude_headline = _words(a.title or " ".join(str(a.text).split()[:15]))
        claims = []
        for c in [c["text"] for c in run[aid]["claims"]]:
            translated = translator.translate(c, "en", "ms")
            q = build_query(translated, "ms", version="v2")
            fb = build_query(translated, "ms", max_terms=3, version="v2")
            status, found = {}, []
            if q:
                with ThreadPoolExecutor(max_workers=len(sources)) as pool:
                    futs = {s.name: pool.submit(retriever._search_one, s, q, fb, "ms") for s in sources if s.enabled}
                for name, f in futs.items():
                    try:
                        items, _ = f.result()
                        kept = [e for e in items if retriever._keep(e)]
                        found += kept
                        status[name] = f"ok ({len(kept)}; {len(items) - len(kept)} excluded)"
                    except Exception as e:                       # one failing source never stops the run
                        status[name] = f"error: {type(e).__name__}"
            matched = matcher.rank(c, found)
            reads = verify_readings(nli, c, [m.passage for m in matched], "en") if matched else []
            claims.append({"claim": c, "translated": translated, "query_ms": q, "status": status, "evidence": [
                {"source": m.evidence.source, "url": m.evidence.url, "domain": m.evidence.domain,
                 "title": m.evidence.title, "lang": m.evidence.lang or "ms", "passage": m.passage,
                 "similarity": m.similarity, "credibility": scorer.score(m.evidence.domain or m.evidence.url).score,
                 "label": r.label, "entailment": r.entailment, "neutral": r.neutral, "contradiction": r.contradiction,
                 "reading": reading}
                for m, (r, reading, _) in zip(matched, reads)]})
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": aid, "claims": claims}, ensure_ascii=False) + "\n")
        print(f"{n}/{len(ids)} {aid}: Malay passages {sum(len(c['evidence']) for c in claims)}  {time.time() - t0:.0f}s",
              flush=True)
    print("saved", out_path)


if __name__ == "__main__":
    main()
