"""Clause-NLI readings of the saved evidence (and, for the removed full-text experiments, page windows).

Kept on 2026-12-14 because it produced the final system's saved clause-NLI data: reports/v8/fulltext_dev.json (dev,
notebook 24) and reports/v10/clauses_test.json (test, notebook 25); figure_check_rerun.py reads both. The page-window
part (windows(), expand_matches(), moved here from src/retrieval/fulltext.py) belonged to the removed experiments
malay_hoax_fulltext(_wide) (notebooks 22-23, archive/removed_versions_2026-12-14/).

Original description (notebook 22):

Uses the same saved evidence as the chosen system (reports/v3 + reports/v4 runs), for the 172 dev articles only
(the test set is not read). For every evidence row it stores the "clauses" NLI reading (src/nli/verifier.py
verify_readings). For evidence with similarity >= 0.6 and credibility >= 0.8 it fetches the page
(src/retrieval/fulltext.py, cached in data/cache/fulltext_cache.json), keeps the 3 windows most similar to the
claim, and stores their NLI readings too, so notebook 22 can try stricter triggers and fewer windows without
fetching again. NLI scores already computed in notebook 21 (reports/v7/nli_dev_rescored.json) are reused.

Run: python -m scripts.evaluation.fulltext_dev      Output: reports/v8/fulltext_dev.json
Notebook 23 (fetch rule similarity >= 0.5 from any source, 1 window):
     python -m scripts.evaluation.fulltext_dev --min-similarity 0.5 --min-credibility 0 --top-windows 1 --out reports/v9/fulltext_wide_dev.json
Notebook 25 (clause readings of the test set's saved evidence, no page fetch):
     python -m scripts.evaluation.fulltext_dev --split test --no-fetch --out reports/v10/clauses_test.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import NLI_VERSIONS  # noqa: E402
from src.matching.semantic import MatchedEvidence, SemanticMatcher  # noqa: E402
from src.nli.verifier import NLIVerifier, verify_readings  # noqa: E402
from src.retrieval.base import Evidence  # noqa: E402
from src.retrieval.fulltext import FullTextFetcher, Page  # noqa: E402
from dataclasses import dataclass  # noqa: E402

# ---- moved from src/retrieval/fulltext.py on 2026-12-14 (only this script uses them)
def windows(page: Page, size: int = 2, max_windows: int = 60, max_words: int = 70) -> list[tuple[str, str]]:
    """Candidate passages: ("description", text) then ("body", `size` consecutive sentences), each at most
    max_words words."""
    out = []
    if len(page.description.split()) >= 6:
        out.append(("description", page.description))
    s = page.sentences
    for i in range(max(len(s) - size + 1, 1 if s else 0)):
        out.append(("body", " ".join(" ".join(s[i:i + size]).split()[:max_words])))
        if len(out) >= max_windows:
            break
    return out


@dataclass
class ExtraPassage:
    parent: int          # index of the matched evidence item the page belongs to
    match: object        # MatchedEvidence (src/matching/semantic.py) for the window
    via: str             # "description" or "body"
    page_url: str


def expand_matches(claims_matches, fetcher: FullTextFetcher, matcher, credibility_of, min_similarity: float,
                   min_credibility: float, top_windows: int, window_min_similarity: float = 0.35,
                   max_workers: int = 6):
    """For each claim's matched evidence, fetch the pages of items with similarity >= min_similarity and
    credibility_of(evidence) >= min_credibility, and return per claim the top_windows windows of each page
    most similar to the claim (similarity >= window_min_similarity) as ExtraPassage, plus (pages tried,
    pages read)."""
    from concurrent.futures import ThreadPoolExecutor
    from src.matching.semantic import MatchedEvidence
    jobs = [(ci, mi, m) for ci, (claim, ms) in enumerate(claims_matches) for mi, m in enumerate(ms)
            if m.similarity >= min_similarity and credibility_of(m.evidence) >= min_credibility and m.evidence.url]
    urls = sorted({m.evidence.url for _, _, m in jobs})
    pages = {}
    if urls:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(urls))) as pool:
            pages = dict(zip(urls, pool.map(fetcher.fetch, urls)))
    extras = [[] for _ in claims_matches]
    for ci, mi, m in jobs:
        page = pages[m.evidence.url]
        cand = [(via, text) for via, text in windows(page) if text.strip() != m.passage.strip()]
        if page.error or not cand:
            continue
        claim = claims_matches[ci][0]
        emb = matcher.encode([claim] + [t for _, t in cand])
        sims = emb[1:] @ emb[0]
        best = sorted(zip(sims, cand), key=lambda x: -x[0])[:top_windows]
        for sim, (via, text) in best:
            if sim >= window_min_similarity:
                extras[ci].append(ExtraPassage(mi, MatchedEvidence(m.evidence, text, round(float(sim), 4)), via, page.url))
    read = sum(1 for p in pages.values() if not p.error and (p.description or p.sentences))
    return extras, (len(urls), read)


OUT = ROOT / "reports" / "v8" / "fulltext_dev.json"
RUNS = [ROOT / "reports" / "v3" / "raw_real_world_v3.json", ROOT / "reports" / "v4" / "raw_new_v4.json"]
MIN_SIMILARITY, MIN_CREDIBILITY, TOP_WINDOWS = 0.6, 0.8, 3          # the widest settings notebook 22 tries
EV_FIELDS = ("source", "title", "snippet", "url", "domain", "lang", "published", "rating", "title_is_claim",
             "claim_reviewed")


class MemoNLI:
    """NLI predictor that reuses stored probabilities and runs the model only for new pairs."""
    def __init__(self, model: NLIVerifier, known: dict):
        self.model, self.known, self.new = model, known, 0

    def __call__(self, premises, hypotheses):
        keys = list(zip(premises, hypotheses))
        miss = sorted({k for k in keys if k not in self.known})
        if miss:
            probs = self.model._predict([p for p, _ in miss], [h for _, h in miss])
            self.known.update(dict(zip(miss, probs.tolist())))
            self.new += len(miss)
        return np.array([self.known[k] for k in keys])


def res(r):
    n, reading, text = r
    return {"label": n.label, "entailment": n.entailment, "neutral": n.neutral, "contradiction": n.contradiction,
            "reading": reading, "read_text": text}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY)
    ap.add_argument("--min-credibility", type=float, default=MIN_CREDIBILITY)
    ap.add_argument("--top-windows", type=int, default=TOP_WINDOWS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--no-fetch", action="store_true", help="clause readings of the saved evidence only")
    args = ap.parse_args(argv)
    out_path = args.out if args.out.is_absolute() else ROOT / args.out
    run = {r["id"]: r for p in RUNS for r in json.loads(p.read_text(encoding="utf-8"))}
    arts = pd.read_csv(ROOT / "data" / "eval" / "evaluation_articles.csv").set_index("id")
    dev = list(arts.index[arts.split == args.split])          # (named dev: the default split)
    assert len(dev) == (172 if args.split == "dev" else 173)

    known = {}
    for r in json.loads((ROOT / "reports" / "v7" / "nli_dev_rescored.json").read_text(encoding="utf-8"))["pairs"]:
        known[(r["passage"], r["claim"])] = r["forward"]          # premise passage, hypothesis claim
        known[(r["claim"], r["passage"])] = r["backward"]         # premise claim, hypothesis passage
    spec = NLI_VERSIONS["clauses"]
    memo = MemoNLI(NLIVerifier(spec["model"], spec["tokenizer"], batch_size=16), known)
    nli = NLIVerifier(predictor=memo)
    matcher, fetcher = SemanticMatcher(), FullTextFetcher()

    # fetch every page first, many at once (requests to one host stay spaced by HttpClient); the loop below then
    # reads them from the cache instead of waiting for each article's slowest page
    from concurrent.futures import ThreadPoolExecutor
    urls = [] if args.no_fetch else sorted({e["url"] for aid in dev for e in run[aid]["evidence"]
                   if e.get("channel", "main") != "debunk" and e.get("url") and e["similarity"] >= args.min_similarity
                   and e["credibility"] >= args.min_credibility})
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=12) as pool:
        for k, _ in enumerate(pool.map(fetcher.fetch, urls), 1):
            if k % 50 == 0 or k == len(urls):
                print(f"prefetch {k}/{len(urls)} pages  {time.time() - t0:.0f}s", flush=True)

    out, t0 = [], time.time()
    for n_art, aid in enumerate(dev, 1):
        lang = arts.at[aid, "lang"]
        rows = [e for e in run[aid]["evidence"] if e.get("channel", "main") != "debunk"]
        claims = list(dict.fromkeys([c["text"] for c in run[aid]["claims"]] + [e["claim"] for e in rows]))
        cred = {e["url"]: e["credibility"] for e in rows}
        per_claim = []
        for c in claims:
            rs = [e for e in rows if e["claim"] == c]
            per_claim.append((c, [MatchedEvidence(Evidence(**{k: e.get(k, "") for k in EV_FIELDS}), e["passage"],
                                                  e["similarity"]) for e in rs], rs))
        extras, (tried, read) = ([[] for _ in per_claim], (0, 0)) if args.no_fetch else expand_matches(
            [(c, ms) for c, ms, _ in per_claim], fetcher, matcher, lambda ev: cred.get(ev.url, 0.0),
            args.min_similarity, args.min_credibility, args.top_windows)
        art = {"id": aid, "pages_tried": tried, "pages_read": read, "claims": []}
        for (c, ms, rs), xs in zip(per_claim, extras):
            base = verify_readings(nli, c, [m.passage for m in ms], lang) if ms else []
            extra = verify_readings(nli, c, [x.match.passage for x in xs], lang) if xs else []
            seen, ranks = {}, []                     # windows of one page come most similar first
            for x in xs:
                ranks.append(seen.get(x.parent, 0))
                seen[x.parent] = ranks[-1] + 1
            art["claims"].append({
                "claim": c,
                "evidence": [{"source": e["source"], "url": e["url"], "domain": e.get("domain", ""), "passage": e["passage"],
                              "similarity": e["similarity"], "credibility": e["credibility"],
                              "saved_nli": e["nli_scores"], **res(r)} for e, r in zip(rs, base)],
                "windows": [{"parent": x.parent, "rank": k, "via": x.via, "page_url": x.page_url,
                             "passage": x.match.passage, "similarity": x.match.similarity, **res(r)}
                            for x, k, r in zip(xs, ranks, extra)]})
        out.append(art)
        print(f"{n_art}/{len(dev)} articles  pages {tried} (read {read})  new NLI pairs so far {memo.new}  {time.time() - t0:.0f}s",
              flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"settings": {"min_similarity": args.min_similarity,
                                                 "min_credibility": args.min_credibility,
                                                 "top_windows": args.top_windows}, "articles": out}, ensure_ascii=False),
                        encoding="utf-8")
    print("saved", out_path)


if __name__ == "__main__":
    main()
