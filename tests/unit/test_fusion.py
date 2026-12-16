"""Unit tests: weighted decision fusion [F] (src/fusion/fusion.py)."""
import pytest

from src.fusion.fusion import EvidenceSignal, article_evidence_score, evidence_score, fuse

SUPPORT = EvidenceSignal(support=0.9, credibility=1.0, similarity=0.8)
REFUTE = EvidenceSignal(support=-0.9, credibility=1.0, similarity=0.8)


def test_evidence_score_is_credibility_and_similarity_weighted():
    """A weak supporting passage (credibility 0.1) and a credible refuting one. Expected: weighted average below 0 (credible source dominates)."""
    weak_support = EvidenceSignal(0.8, credibility=0.1, similarity=0.5)       # low-credibility site
    strong_refute = EvidenceSignal(-0.8, credibility=1.0, similarity=0.5)
    raw = evidence_score([weak_support, strong_refute])
    assert raw == pytest.approx((0.8 * 0.05 - 0.8 * 0.5) / 0.55)
    assert raw < 0                                                            # credible source dominates


def test_evidence_score_none_when_no_usable_evidence():
    """No evidence, or evidence with credibility 0. Expected: None."""
    assert evidence_score([]) is None
    assert evidence_score([EvidenceSignal(0.9, 0.0, 0.8)]) is None


def test_formula_final_is_w1_p_plus_w2_e():
    """P = 0.8 with strong support, w1 = 0.4. Expected: Final = 0.4 x 0.8 + 0.6 x E, verdict True."""
    r = fuse(0.8, [SUPPORT], w1=0.4, w2=0.6)
    e = (0.9 + 1) / 2
    assert r.evidence_score == pytest.approx(e)
    assert r.final_score == pytest.approx(0.4 * 0.8 + 0.6 * e, abs=1e-4)
    assert r.verdict == "True"


def test_refuting_evidence_gives_false():
    """P = 0.3 with strong refutation (w1 0.4). Expected: verdict False, Final <= 0.35."""
    r = fuse(0.3, [REFUTE], w1=0.4, w2=0.6)
    assert r.verdict == "False" and r.final_score <= 0.35


def test_mixed_signals_give_uncertain_and_note_disagreement():
    """P = 0.1 but evidence supports (w1 0.4, Uncertain band 0.35-0.65). Expected: Uncertain, with the note 'classifier and evidence disagree'."""
    r = fuse(0.1, [SUPPORT], w1=0.4, w2=0.6, true_threshold=0.65, false_threshold=0.35)
    assert r.verdict == "Uncertain"
    assert "classifier and evidence disagree" in r.notes


def test_no_evidence_uses_classifier_with_stricter_margin_and_lower_confidence():
    """No evidence, classifier-only margin 0.85, and P = 0.95 / 0.05 / 0.75. Expected: True / False / Uncertain; weights (1, 0); confidence halved."""
    assert fuse(0.95, [], no_evidence_margin=0.85).verdict == "True"
    assert fuse(0.05, [], no_evidence_margin=0.85).verdict == "False"
    r = fuse(0.75, [], no_evidence_margin=0.85)
    assert r.verdict == "Uncertain" and (r.w1, r.w2) == (1.0, 0.0)
    assert r.confidence == pytest.approx(abs(0.75 - 0.5) * 2 * 0.5)


def test_no_classifier_uses_evidence_only():
    """No classifier, refuting evidence. Expected: weights (0, 1), verdict False."""
    r = fuse(None, [REFUTE])
    assert (r.w1, r.w2) == (0.0, 1.0) and r.verdict == "False"


def test_nothing_available_is_uncertain():
    """No classifier and no evidence. Expected: Uncertain, score 0.5, confidence 0."""
    r = fuse(None, [])
    assert r.verdict == "Uncertain" and r.final_score == 0.5 and r.confidence == 0


def test_boundaries_are_inclusive():
    """Final exactly 0.65 and exactly 0.35. Expected: True and False (thresholds inclusive, no float error)."""
    neutral = [EvidenceSignal(0.0, 1.0, 1.0)]                                 # E = 0.5
    assert fuse(1.0, neutral, w1=0.3, w2=0.7, true_threshold=0.65).verdict == "True"     # 0.3 + 0.35 = 0.65
    assert fuse(0.0, neutral, w1=0.3, w2=0.7, false_threshold=0.35).verdict == "False"   # 0.35


@pytest.mark.parametrize("kwargs", [dict(w1=0.5, w2=0.6), dict(w1=-0.1, w2=1.1),
                                    dict(true_threshold=0.4), dict(false_threshold=0.6)])
def test_invalid_parameters_rejected(kwargs):
    """Weights not summing to 1, negative weight, thresholds on the wrong side of 0.5. Expected: ValueError."""
    with pytest.raises(ValueError):
        fuse(0.5, [SUPPORT], **kwargs)


def test_invalid_probability_rejected():
    """P = 1.5. Expected: ValueError."""
    with pytest.raises(ValueError):
        fuse(1.5, [])


def test_final_score_and_confidence_in_range():
    """Every combination of P and evidence. Expected: Final and confidence in [0, 1]."""
    for p in (0.0, 0.3, 0.5, 0.9, 1.0):
        for s in ([], [SUPPORT], [REFUTE], [SUPPORT, REFUTE]):
            r = fuse(p, s)
            assert 0 <= r.final_score <= 1 and 0 <= r.confidence <= 1


# ------------------------------------------------------------------ articles: several claims
def test_pool_aggregation_weights_every_passage_of_every_claim():
    """Article with two claims, 'pool' aggregation.
    Expected: same result as one flat list of all passages (claims with more evidence count more)."""
    claim_a, claim_b = [SUPPORT, SUPPORT], [REFUTE]
    assert article_evidence_score([claim_a, claim_b], "pool") == pytest.approx(evidence_score(claim_a + claim_b))


def test_mean_aggregation_counts_each_claim_equally():
    """Two supporting passages for claim A, one refuting passage for claim B, 'mean' aggregation.
    Expected: (+0.9 + -0.9) / 2 = 0, regardless of how many passages each claim has."""
    assert article_evidence_score([[SUPPORT, SUPPORT], [REFUTE]], "mean") == pytest.approx(0.0)


def test_min_aggregation_lets_the_most_refuted_claim_decide():
    """One supported claim and one refuted claim, 'min' aggregation.
    Expected: the refuted claim's score (-0.9): one false core claim makes the article false."""
    assert article_evidence_score([[SUPPORT], [REFUTE]], "min") == pytest.approx(-0.9)


def test_claims_without_evidence_are_ignored():
    """Three claims, only one with usable evidence.
    Expected: the article score equals that claim's score for every aggregation; None if no claim has evidence."""
    for method in ("pool", "mean", "min"):
        assert article_evidence_score([[], [SUPPORT], []], method) == pytest.approx(0.9)
        assert article_evidence_score([[], []], method) is None


def test_fuse_accepts_per_claim_signal_lists():
    """fuse() given a list of per-claim lists.
    Expected: n_evidence counts all passages, and a flat list gives the same result as a single claim."""
    grouped = fuse(0.7, [[SUPPORT], [SUPPORT, REFUTE]], aggregation="pool")
    assert grouped.n_evidence == 3
    assert fuse(0.7, [SUPPORT]).final_score == fuse(0.7, [[SUPPORT]]).final_score


def test_unknown_aggregation_rejected():
    """aggregation='median' (not supported). Expected: ValueError."""
    with pytest.raises(ValueError):
        fuse(0.5, [SUPPORT], aggregation="median")


def test_min_similarity_ignores_loosely_related_passages():
    """A close supporting passage (sim 0.8) and a loosely related 'contradiction' (sim 0.5), cut-off 0.6.
    Expected: only the close passage counts (score +0.9); with the default cut-off both count."""
    loose_refute = EvidenceSignal(-0.9, credibility=1.0, similarity=0.5)
    assert evidence_score([SUPPORT, loose_refute], min_similarity=0.6) == pytest.approx(0.9)
    assert evidence_score([SUPPORT, loose_refute], min_similarity=0.35) < 0.9


def test_similarity_power_favours_close_matches():
    """Same two passages with similarity power 1 and 4.
    Expected: power 4 moves the score towards the closely matching (supporting) passage."""
    loose_refute = EvidenceSignal(-0.9, credibility=1.0, similarity=0.5)
    p1 = evidence_score([SUPPORT, loose_refute], similarity_power=1)
    p4 = evidence_score([SUPPORT, loose_refute], similarity_power=4)
    assert p4 > p1 and p4 > 0


def test_config_defaults_are_the_tuned_values():
    """Default fusion settings in src/config.py. Expected: the values chosen on the dev set in notebook 09
    (reports/e2e/fusion_params.json)."""
    import json
    from src import config
    tuned = json.loads((config.ROOT / "reports" / "e2e" / "fusion_params.json").read_text())
    for key, value in tuned.items():
        assert getattr(config, key) == value


def test_v2_config_is_the_notebook_12_choice():
    """Version 2 settings in src/config.py. Expected: the fusion parameters and NLI options chosen on the dev set
    in notebook 12 (reports/improvements/fusion_params_v2.json); v1 keeps notebook 09's values."""
    import json
    from src import config
    v2 = json.loads((config.ROOT / "reports" / "improvements" / "fusion_params_v2.json").read_text())
    f = config.FUSION_PARAMS_V2
    assert (f["w1"], f["w2"], f["aggregation"], f["min_similarity"], f["similarity_power"]) == (
        v2["FUSION_W1"], v2["FUSION_W2"], v2["CLAIM_AGGREGATION"], v2["EVIDENCE_MIN_SIMILARITY"], v2["SIMILARITY_POWER"])
    assert (f["true_threshold"], f["false_threshold"], f["no_evidence_margin"]) == (
        v2["TRUE_THRESHOLD"], v2["FALSE_THRESHOLD"], v2["NO_EVIDENCE_MARGIN"])
    nli = config.NLI_VERSIONS["v2"]
    assert nli["contradiction_weight"] == v2["CONTRADICTION_WEIGHT"] and nli["rating_aware"] == v2["RATING_AWARE"]
    assert config.SYSTEM_VERSIONS["v2"]["classifier"] == v2["CLASSIFIER"]
    assert config.FUSION_PARAMS_V1["w1"] == config.FUSION_W1                     # v1 unchanged
