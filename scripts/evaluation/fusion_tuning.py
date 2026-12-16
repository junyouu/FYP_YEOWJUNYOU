"""Fusion tuning and evaluation helpers for the end-to-end set (the procedure of notebook 09, reusable).

Notebook 09 tuned the original system inline. Notebook 12 compares several system versions, and each must be
tuned the SAME way, so the three steps live here. Notebook 12 checks that this module reproduces notebook 09's
chosen parameters on the original run before using it.

A system run is a DataFrame indexed by article id with columns: lang, label, split, truth ("True"/"False"),
p_real (classifier P) and signals (one list of EvidenceSignal per claim).

Step 1  evidence scoring:  aggregation x min_similarity x similarity power, by evidence-only dev accuracy
Step 2  fusion weight:     w1 in 0..1 at a 0.5 cut-off, by smoothed dev accuracy (3-point rolling mean)
Step 3  Uncertain band:    delta x no-evidence margin, by decision score (+1 correct, -1 wrong, 0 Uncertain)

version="v2" (notebook 12) adds delta ~ 0 (no Uncertain band) to Step 3. In notebook 09's procedure Step 2 scores
the weight with no band but Step 3 starts at delta = 0.01, so a weight that leaves many articles just above or
below 0.5 (e.g. evidence only, when most Malay evidence is neutral) wins Step 2 and then turns those articles
into "Uncertain" in Step 3. Letting Step 3 keep "no band" judges both steps the same way. version="v1" is
notebook 09's procedure unchanged.
"""
from itertools import product

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE
from src.fusion.fusion import article_evidence_score, fuse

AGGS, SIMS, POWERS = ["pool", "mean", "min"], [0.35, 0.45, 0.55, 0.65], [1, 2, 4]
W1 = np.round(np.arange(0, 1.0001, 0.05), 2)
DELTAS = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]
NO_BAND = 1e-6                                # "no Uncertain band": True above 0.5, False below
MARGINS = [0.51, 0.65, 0.75, 0.85, 0.95]
ORIGINAL_DEFAULTS = dict(w1=0.4, aggregation="pool", delta=0.15, margin=0.85, min_similarity=0.35, power=1.0)


def verdicts(d, w1=0.4, aggregation="pool", delta=0.15, margin=0.85, min_similarity=0.35, power=1.0):
    out = []
    for p, s in zip(d.p_real, d.signals):
        r = fuse(p, s, w1=w1, w2=round(1 - w1, 10), true_threshold=0.5 + delta, false_threshold=0.5 - delta,
                 no_evidence_margin=margin, aggregation=aggregation, min_similarity=min_similarity,
                 similarity_power=power)
        out.append(r.verdict)
    return pd.Series(out, index=d.index)


def classifier_verdicts(d):
    return pd.Series(np.where(d.p_real >= 0.5, "True", "False"), index=d.index)


def evidence_verdicts(d, aggregation="pool", min_similarity=0.35, power=1.0):
    out = []
    for s in d.signals:
        raw = article_evidence_score(s, aggregation, min_similarity, power)
        out.append("Uncertain" if raw is None else ("True" if raw >= 0 else "False"))
    return pd.Series(out, index=d.index)


def metrics(pred, truth):
    correct, wrong = (pred == truth), (pred != truth) & (pred != "Uncertain")
    decided = pred != "Uncertain"
    fake = truth == "False"
    return {"accuracy": correct.mean(),                                   # Uncertain counts as not correct
            "coverage": decided.mean(),
            "accuracy_when_decided": correct[decided].mean() if decided.any() else np.nan,
            "decision_score": (correct.sum() - wrong.sum()) / len(pred),
            "fake_recall": (pred[fake] == "False").mean(),
            "real_recall": (pred[~fake] == "True").mean(),
            "wrong": int(wrong.sum())}


def bootstrap_ci(pred, truth, n=2000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    ok = (pred == truth).to_numpy()
    accs = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(n)]
    return np.percentile(accs, [2.5, 97.5])


def mcnemar_exact(pred_a, pred_b, truth):
    """Exact (binomial) McNemar test on paired verdicts. Returns (b only-A-correct, c only-B-correct, p-value)."""
    from scipy.stats import binomtest
    a_ok, b_ok = (pred_a == truth).to_numpy(), (pred_b == truth).to_numpy()
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(min(only_a, only_b), n, 0.5).pvalue
    return only_a, only_b, p


def tune(dev, version="v1"):
    """The three tuning steps of notebook 09 on the dev articles. Returns (params, tables).
    version="v2" also lets Step 3 choose no Uncertain band (see the module docstring)."""
    if version not in ("v1", "v2"):
        raise ValueError("version must be v1 or v2")
    deltas = DELTAS if version == "v1" else [NO_BAND] + DELTAS
    rows = []
    for agg, smin, pw in product(AGGS, SIMS, POWERS):
        rows.append({"aggregation": agg, "min_similarity": smin, "power": pw,
                     **metrics(evidence_verdicts(dev, agg, smin, pw), dev.truth)})
    g0 = pd.DataFrame(rows)
    b0 = g0.sort_values(["accuracy", "coverage", "power", "min_similarity"], ascending=[False, False, True, True]).iloc[0]
    ev = dict(aggregation=b0.aggregation, min_similarity=float(b0.min_similarity), power=float(b0.power))

    rows = []
    for w1 in W1:
        rows.append({"w1": w1, **metrics(verdicts(dev, w1=w1, delta=1e-6, margin=0.5 + 1e-6, **ev), dev.truth)})
    g1 = pd.DataFrame(rows)
    g1["smoothed_accuracy"] = g1.accuracy.rolling(3, center=True, min_periods=2).mean()
    w1_best = float(g1.sort_values(["smoothed_accuracy", "accuracy"], ascending=False).iloc[0].w1)

    rows = []
    for delta, margin in product(deltas, MARGINS):
        rows.append({"delta": delta if delta == NO_BAND else round(delta, 2), "margin": round(margin, 2),
                     **metrics(verdicts(dev, w1=w1_best, delta=delta, margin=margin, **ev), dev.truth)})
    g2 = pd.DataFrame(rows)
    b2 = g2.sort_values(["decision_score", "coverage"], ascending=False).iloc[0]
    params = dict(w1=w1_best, delta=float(b2.delta), margin=float(b2.margin), **ev)
    return params, {"step1": g0, "step2": g1, "step3": g2}


def params_to_config(p):
    """Tuned parameters in the names used by src/config.py and reports/e2e/fusion_params.json."""
    return {"FUSION_W1": p["w1"], "FUSION_W2": round(1 - p["w1"], 10), "CLAIM_AGGREGATION": p["aggregation"],
            "EVIDENCE_MIN_SIMILARITY": p["min_similarity"], "SIMILARITY_POWER": p["power"],
            "TRUE_THRESHOLD": round(0.5 + p["delta"], 6), "FALSE_THRESHOLD": round(0.5 - p["delta"], 6),
            "NO_EVIDENCE_MARGIN": p["margin"]}
