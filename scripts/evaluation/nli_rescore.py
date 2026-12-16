"""Score every saved (claim, evidence passage) pair with the improved NLI model (notebook 12).

    python scripts/evaluation/nli_rescore.py reports/e2e/e2e_raw_results.json reports/improvements/e2e_raw_v2.json
    python scripts/evaluation/nli_rescore.py --factcheck reports/improvements/e2e_raw_v2.json ...

The end-to-end runs store each matched passage with the ORIGINAL NLI model's probabilities. This script
adds the improved model's probabilities for the same pairs, so both models can be compared on exactly the
same evidence without calling the sources again. Results are cached in reports/improvements/nli_v2_cache.json
(key: sha1 of claim + passage -> [entailment, neutral, contradiction]).

--factcheck: for every Google Fact Check passage, the rating and the fact-checked claim are looked up in the
retrieval cache (data/cache/evidence_cache.json), and the pair (fact-checked claim -> article claim) is scored
with BOTH NLI models for the rating-aware option (src/nli/verifier.py: factcheck_support). Saved to
reports/improvements/nli_factcheck_cache.json: {"lookup": {passage key: [rating, claim]}, "v1": {...}, "v2": {...}}.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import EVIDENCE_CACHE, NLI_MODEL, NLI_MODEL_V2, NLI_TOKENIZER  # noqa: E402
from src.nli.verifier import NLIVerifier  # noqa: E402

CACHE = ROOT / "reports" / "improvements" / "nli_v2_cache.json"
FC_CACHE = ROOT / "reports" / "improvements" / "nli_factcheck_cache.json"
TEMPLATES = ("It is false that ", "It is true that ", "Tidak benar bahawa ", "Adalah benar bahawa ")


def pair_key(claim: str, passage: str) -> str:
    return hashlib.sha1(f"{claim}\x00{passage}".encode("utf-8")).hexdigest()


def load_cache() -> dict:
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def main(paths, threads=4):
    cache = load_cache()
    pairs = {}
    for path in paths:
        for r in json.loads(Path(path).read_text(encoding="utf-8")):
            for e in r["evidence"]:
                k = pair_key(e["claim"], e["passage"])
                if k not in cache:
                    pairs[k] = (e["claim"], e["passage"])
    print(f"{len(pairs)} new pairs to score ({len(cache)} cached)", flush=True)
    if pairs:
        import torch
        torch.set_num_threads(threads)        # avoid oversubscription when other jobs share the CPU
        nli = NLIVerifier(model_name=NLI_MODEL_V2, tokenizer_name=NLI_MODEL_V2)
        keys, t = list(pairs), time.time()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(keys), 16):
            chunk = keys[i:i + 16]
            probs = nli._predict([pairs[k][1] for k in chunk], [pairs[k][0] for k in chunk])
            cache.update({k: [round(float(x), 5) for x in p] for k, p in zip(chunk, probs)})
            if (i // 16) % 10 == 9 or i + 16 >= len(keys):            # save progress regularly
                CACHE.write_text(json.dumps(cache), encoding="utf-8")
                print(f"  {min(i + 16, len(keys))}/{len(keys)} ({time.time() - t:.0f}s)", flush=True)
    print(f"saved {CACHE} ({len(cache)} pairs)")


def reviewed_claim(snippet: str) -> str:
    """The fact-checked claim inside a rating sentence made by sources.rating_sentence()."""
    for t in TEMPLATES:
        if snippet.startswith(t):
            return snippet[len(t):]
    if snippet.startswith("Fact-checkers rated the claim '") and "' as: " in snippet:
        return snippet[len("Fact-checkers rated the claim '"):snippet.rindex("' as: ")]
    return ""


def load_fc_cache() -> dict:
    return json.loads(FC_CACHE.read_text(encoding="utf-8")) if FC_CACHE.exists() else {"lookup": {}, "v1": {}, "v2": {}}


def factcheck(paths, threads=4):
    retrieval = json.loads(EVIDENCE_CACHE.read_text(encoding="utf-8"))
    by_passage = {}
    for key, entry in retrieval.items():
        if key.startswith("google_factcheck|"):
            for e in entry["v"]:
                by_passage[pair_key(e["url"], e["snippet"])] = [e.get("rating", ""), reviewed_claim(e["snippet"])]
    fc = load_fc_cache()
    pairs = {}
    for path in paths:
        for r in json.loads(Path(path).read_text(encoding="utf-8")):
            for e in r["evidence"]:
                if e["source"] != "google_factcheck":
                    continue
                pk = pair_key(e["url"], e["passage"])
                rating, reviewed = by_passage.get(pk, ["", reviewed_claim(e["passage"])])
                fc["lookup"][pk] = [rating, reviewed]
                if reviewed:
                    pairs[pair_key(e["claim"], reviewed)] = (e["claim"], reviewed)
    import torch
    torch.set_num_threads(threads)
    # "<v>": premise = fact-checked claim, hypothesis = article claim; "<v>_rev": the reverse direction
    for version, (model, tok) in {"v1": (NLI_MODEL, NLI_TOKENIZER), "v2": (NLI_MODEL_V2, NLI_MODEL_V2)}.items():
        nli = None
        for store, reverse in ((version, False), (version + "_rev", True)):
            fc.setdefault(store, {})
            todo = [k for k in pairs if k not in fc[store]]
            print(f"{store}: {len(todo)} fact-check pairs to score", flush=True)
            if todo:
                nli = nli or NLIVerifier(model_name=model, tokenizer_name=tok)
                for i in range(0, len(todo), 16):
                    chunk = todo[i:i + 16]
                    prem = [pairs[k][0 if reverse else 1] for k in chunk]
                    hyp = [pairs[k][1 if reverse else 0] for k in chunk]
                    probs = nli._predict(prem, hyp)
                    fc[store].update({k: [round(float(x), 5) for x in p] for k, p in zip(chunk, probs)})
    missing = sum(1 for v in fc["lookup"].values() if not v[0])
    FC_CACHE.write_text(json.dumps(fc), encoding="utf-8")
    print(f"saved {FC_CACHE}: {len(fc['lookup'])} fact-check passages ({missing} without a cached rating)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--factcheck":
        factcheck(args[1:])
    else:
        main(args or [ROOT / "reports" / "e2e" / "e2e_raw_results.json"])
