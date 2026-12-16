"""Unit tests: fusion tuning and evaluation helpers (scripts/evaluation/fusion_tuning.py).

Every system version in notebooks 09 and 12 is tuned with these functions, so the comparison between the
original and the improved system is only fair if they behave as specified.
"""
import numpy as np
import pandas as pd
import pytest

from scripts.evaluation import fusion_tuning as ft
from src.fusion.fusion import EvidenceSignal


def _articles(n=12, seed=0):
    """Small synthetic dev set: half real, half fake; evidence mostly neutral (E close to 0.5) with a weak
    correct lean, and a classifier P that is right most of the time."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = i % 2
        lean = 0.04 if label else -0.04
        p = 0.8 if label else 0.2
        if i % 5 == 0:
            p = 1 - p                                   # some classifier mistakes
        rows.append({"id": f"a{i}", "lang": "ms", "label": label, "split": "dev", "p_real": p,
                     "signals": [[EvidenceSignal(lean + rng.normal(0, 0.01), 0.9, 0.8)]]})
    d = pd.DataFrame(rows).set_index("id")
    d["truth"] = d.label.map({1: "True", 0: "False"})
    return d


def test_metrics_count_uncertain_as_not_correct():
    """Four verdicts: 2 right, 1 wrong, 1 Uncertain. Expected: accuracy 0.5, coverage 0.75, decision score 0.25."""
    pred = pd.Series(["True", "False", "True", "Uncertain"])
    truth = pd.Series(["True", "False", "False", "True"])
    m = ft.metrics(pred, truth)
    assert m["accuracy"] == 0.5 and m["coverage"] == 0.75 and m["decision_score"] == 0.25 and m["wrong"] == 1


def test_mcnemar_counts_discordant_pairs():
    """System A right on 1 article B gets wrong; B right on 4 that A gets wrong. Expected: counts (1, 4) and an
    exact two-sided binomial p-value of 0.375."""
    truth = pd.Series(["True"] * 6)
    a = pd.Series(["True", "False", "False", "False", "False", "True"])
    b = pd.Series(["False", "True", "True", "True", "True", "True"])
    only_a, only_b, p = ft.mcnemar_exact(a, b, truth)
    assert (only_a, only_b) == (1, 4) and p == pytest.approx(0.375)


def test_v1_procedure_never_chooses_no_band_and_v2_may():
    """Tuning both procedures on the same dev set. Expected: v1 (notebook 09) only uses deltas from 0.01 up;
    v2 also offers no band (1e-6) in Step 3."""
    d = _articles()
    p1, t1 = ft.tune(d, version="v1")
    _, t2 = ft.tune(d, version="v2")
    assert p1["delta"] >= 0.01 and t1["step3"].delta.min() == 0.01
    assert t2["step3"].delta.min() == ft.NO_BAND


def test_v2_procedure_keeps_answers_when_evidence_is_near_neutral():
    """Dev set where evidence is near 0.5 (as for Malay articles). Expected: the v2 procedure answers at least as
    many articles correctly as v1 (it can drop the Uncertain band that hides correct near-0.5 verdicts)."""
    d = _articles(24)
    acc = {v: ft.metrics(ft.verdicts(d, **ft.tune(d, version=v)[0]), d.truth)["accuracy"] for v in ("v1", "v2")}
    assert acc["v2"] >= acc["v1"]


def test_params_to_config_keeps_the_no_band_thresholds_valid():
    """Tuned parameters with delta = 1e-6. Expected: thresholds keep 6 decimals (0.500001 / 0.499999), so
    fusion's false < 0.5 < true check still holds."""
    cfg = ft.params_to_config({"w1": 0.3, "delta": ft.NO_BAND, "margin": 0.51, "aggregation": "pool",
                               "min_similarity": 0.35, "power": 4.0})
    assert cfg["FALSE_THRESHOLD"] < 0.5 < cfg["TRUE_THRESHOLD"]
    assert cfg["FUSION_W1"] + cfg["FUSION_W2"] == pytest.approx(1)


def test_unknown_tuning_version_rejected():
    """Unknown procedure name. Expected: ValueError."""
    with pytest.raises(ValueError):
        ft.tune(_articles(), version="v3")
