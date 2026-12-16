"""Component ablation of the final system: full system vs classifier only vs evidence only, with exact McNemar tests.

    python scripts/evaluation/ablation_final.py --split dev
    python scripts/evaluation/ablation_final.py --split test --confirm-test     (only with the user's approval)

Same saved inputs as notebooks 24/25 (dev/test) and 27 (figure check, rules V2), so nothing is retrieved again:
  P(real)        the final system's classifiers (models/welfake_lr_styleless_pipeline.joblib, malay_lr_hoax_pipeline)
  evidence       saved passages with clause-level NLI readings + the Malay passages of English articles, top 5 per claim
  figure check   reports/v12/figure_check_rerun_<split>.json; a conflict makes the article False (src/pipeline.py)

Systems (definitions as in notebooks 15 and 17, so the rows compare with the earlier ablations):
  full             fuse(P, evidence) with FUSION_PARAMS_CLAUSES_PLUS, then the figure check
  classifier only  True if P(real) >= 0.5 else False
  evidence only    sign of the article evidence score with the final system's evidence settings; Uncertain if none
Uncertain counts as wrong. Writes reports/v13/ablation_<split>.csv, ablation_<split>_mcnemar.csv,
ablation_<split>_verdicts.csv. Nothing is tuned here.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from scripts.evaluation import fusion_tuning as ft
from src.config import CLASSIFIER_VERSIONS, FUSION_PARAMS_CLAUSES_PLUS, MATCH_TOP_K, NLI_VERSIONS, SYSTEM_VERSIONS
from src.fusion.fusion import EvidenceSignal
from src.nli.verifier import FACT_CHECK_SOURCES
from src.pipeline import MisinformationPipeline
from src.preprocessing import english as en_pp, malay as ms_pp

SAVED = {"dev": (ROOT / "reports" / "v8" / "fulltext_dev.json", ROOT / "reports" / "v10" / "malay_search_dev.jsonl"),
         "test": (ROOT / "reports" / "v10" / "clauses_test.json", ROOT / "reports" / "v10" / "malay_search_test.jsonl")}
EXPECTED_FULL = {"dev": 140, "test": 131}          # notebook 27 (figure check V2)
OUT = ROOT / "reports" / "v13"
FULL, CLF, EVI = "Full final system", "Classifier only", "Evidence only"


def load(split):
    spec = SYSTEM_VERSIONS["final"]
    assert spec["fusion"] == FUSION_PARAMS_CLAUSES_PLUS and spec["nli"] == "clauses" and spec["classifier"] == "malay_hoax"
    arts = pd.read_csv(ROOT / "data" / "eval" / "evaluation_articles.csv").fillna({"title": ""}).set_index("id")
    arts = arts[arts.split == split]
    ft_path, ms_path = SAVED[split]
    FT = {a["id"]: a for a in json.loads(ft_path.read_text(encoding="utf-8"))["articles"]}
    MS = {d["id"]: d for d in map(json.loads, ms_path.read_text(encoding="utf-8").splitlines())}
    assert set(FT) == set(arts.index)
    fig = {r["id"]: r for r in json.loads((ROOT / "reports" / "v12" / f"figure_check_rerun_{split}.json")
                                          .read_text(encoding="utf-8"))["articles"]}

    validate = MisinformationPipeline(version="v3").validate
    text = {i: validate(f"{a.title}\n{a.text}") for i, a in arts.iterrows()}
    P = {}
    for lang, prep in (("en", en_pp.preprocess_styleless), ("ms", ms_pp.preprocess_clean)):
        ids = [i for i in arts.index if arts.at[i, "lang"] == lang]
        m = joblib.load(CLASSIFIER_VERSIONS[spec["classifier"]][lang][0])
        P.update(zip(ids, m.predict_proba([prep(text[i]) for i in ids])[:, list(m.classes_).index(1)]))

    w0 = NLI_VERSIONS["clauses"]["contradiction_weight"]
    ms_rows = {(aid, c["claim"]): c["evidence"] for aid, d in MS.items() for c in d["claims"]}
    rows = []
    for aid in arts.index:
        groups = [sorted(c["evidence"] + ms_rows.get((aid, c["claim"]), []), key=lambda e: -e["similarity"])[:MATCH_TOP_K]
                  for c in FT[aid]["claims"]]
        signals = [[EvidenceSignal(e["entailment"] - (1.0 if e["source"] in FACT_CHECK_SOURCES else w0) * e["contradiction"],
                                   e["credibility"], e["similarity"]) for e in g] for g in groups]
        rows.append({"id": aid, "lang": arts.at[aid, "lang"], "group": arts.at[aid, "subset"],
                     "label": int(arts.at[aid, "label"]), "p_real": P[aid], "signals": signals,
                     "figure_conflict": bool(fig[aid]["conflicts"])})
    d = pd.DataFrame(rows).set_index("id")
    d["truth"] = d.label.map({1: "True", 0: "False"})
    return d


def predictions(d):
    f = FUSION_PARAMS_CLAUSES_PLUS
    full = ft.verdicts(d, w1=f["w1"], aggregation=f["aggregation"], delta=round(f["true_threshold"] - 0.5, 6),
                       margin=f["no_evidence_margin"], min_similarity=f["min_similarity"], power=f["similarity_power"])
    full[d.figure_conflict] = "False"
    return {FULL: full, CLF: ft.classifier_verdicts(d),
            EVI: ft.evidence_verdicts(d, f["aggregation"], f["min_similarity"], f["similarity_power"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--confirm-test", action="store_true", help="required for the test set (user approval)")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        sys.exit("the test set is scored only with the user's approval: add --confirm-test")
    d = load(args.split)
    pred = predictions(d)
    n_full = int((pred[FULL] == d.truth).sum())
    assert n_full == EXPECTED_FULL[args.split], f"full system {n_full}, expected {EXPECTED_FULL[args.split]}"

    rows = []
    for name, v in pred.items():
        m = ft.metrics(v, d.truth)
        lo, hi = ft.bootstrap_ci(v, d.truth)
        r = {"system": name, "correct": int((v == d.truth).sum()), "articles": len(d), "accuracy": round(m["accuracy"], 4),
             "95% CI": f"{lo:.3f}-{hi:.3f}", "fake recall": round(m["fake_recall"], 4), "real recall": round(m["real_recall"], 4),
             "Uncertain": int((v == "Uncertain").sum())}
        for lg, tag in (("en", "English"), ("ms", "Malay")):
            k = d.lang == lg
            r[tag] = f"{int((v[k] == d.truth[k]).sum())}/{int(k.sum())}"
        rows.append(r)
    table = pd.DataFrame(rows).set_index("system")

    tests = []
    for other in (CLF, EVI):
        for scope, k in (("all", d.index == d.index), ("English", d.lang == "en"), ("Malay", d.lang == "ms")):
            only_other, only_full, p = ft.mcnemar_exact(pred[other][k], pred[FULL][k], d.truth[k])
            tests.append({"comparison": f"{FULL} vs {other}", "articles": scope, "only component right": only_other,
                          "only full right": only_full, "exact McNemar p": round(p, 4)})
    mc = pd.DataFrame(tests)

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"ablation_{args.split}.csv")
    mc.to_csv(OUT / f"ablation_{args.split}_mcnemar.csv", index=False)
    pd.DataFrame(pred).assign(truth=d.truth, lang=d.lang, group=d.group, p_real=d.p_real.round(4)) \
        .to_csv(OUT / f"ablation_{args.split}_verdicts.csv")
    pd.set_option("display.width", 200)
    print(f"{args.split} set, {len(d)} articles\n")
    print(table.to_string(), "\n")
    print(mc.to_string(index=False))


if __name__ == "__main__":
    main()
