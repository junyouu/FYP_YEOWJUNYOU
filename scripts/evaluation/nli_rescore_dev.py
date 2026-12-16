"""Re-score the dev articles' evidence with NLI at full precision, in both directions (notebook 21).

The saved runs (reports/v3/raw_real_world_v3.json, reports/v4/raw_new_v4.json) keep NLI probabilities rounded to
4 decimals, which is too coarse to compare entailment with contradiction when both are tiny. This script reads
the same claim-passage pairs of the 172 dev articles (the test set is not read) and stores, per pair:
  forward  = premise passage, hypothesis claim   (what the system uses now)
  backward = premise claim,   hypothesis passage (does the claim imply the passage?)
Each is [P(entailment), P(neutral), P(contradiction)] from the system's NLI model (NLI_VERSIONS["v2"]).

Run: python -m scripts.evaluation.nli_rescore_dev      Output: reports/v7/nli_dev_rescored.json
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import NLI_VERSIONS  # noqa: E402
from src.nli.verifier import NLIVerifier  # noqa: E402

OUT = ROOT / "reports" / "v7" / "nli_dev_rescored.json"
RUNS = [ROOT / "reports" / "v3" / "raw_real_world_v3.json", ROOT / "reports" / "v4" / "raw_new_v4.json"]


def dev_pairs():
    run = {r["id"]: r for p in RUNS for r in json.loads(p.read_text(encoding="utf-8"))}
    arts = pd.read_csv(ROOT / "data" / "eval" / "evaluation_articles.csv")
    dev = arts.loc[arts.split == "dev", "id"].tolist()
    assert len(dev) == 172
    pairs = {(e["claim"], e["passage"]) for i in dev for e in run[i]["evidence"] if e.get("channel", "main") != "debunk"}
    return sorted(pairs)


def main(batch=64):
    pairs = dev_pairs()
    spec = NLI_VERSIONS["v2"]
    nli = NLIVerifier(spec["model"], spec["tokenizer"], batch_size=16)
    out, t0 = [], time.time()
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        claims, passages = [c for c, _ in chunk], [p for _, p in chunk]
        fwd = nli._predict(passages, claims)
        bwd = nli._predict(claims, passages)
        out += [{"claim": c, "passage": p, "forward": f.tolist(), "backward": b.tolist()}
                for (c, p), f, b in zip(chunk, fwd, bwd)]
        print(f"{len(out)}/{len(pairs)} pairs  {time.time() - t0:.0f}s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"model": spec["model"], "labels": ["entailment", "neutral", "contradiction"],
                               "articles": "dev (172)", "pairs": out}, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
