"""Unit tests: NLI verification [D] (src/nli/verifier.py)."""
import numpy as np
import pytest

from src.nli.verifier import LABELS, NLIResult, NLIVerifier


def test_support_score_is_entailment_minus_contradiction():
    """Support score s = P(entail) - P(contradict). Expected: 0.6 and -0.85."""
    assert NLIResult("entailment", 0.7, 0.2, 0.1).support == 0.6
    assert NLIResult("contradiction", 0.05, 0.05, 0.9).support == -0.85


def test_verify_maps_probabilities_to_labels(stub_nli):
    """Stub NLI on supporting, contradicting and unrelated premises. Expected: entailment, contradiction, neutral."""
    v = NLIVerifier(predictor=stub_nli)
    r = v.verify("Eiffel Tower is in Paris", ["The Eiffel Tower is in Paris France",
                                              "The Eiffel Tower is not in Paris",
                                              "Bananas are yellow"])
    assert [x.label for x in r] == ["entailment", "contradiction", "neutral"]
    assert r[0].support > 0 > r[1].support


def test_premise_is_evidence_and_hypothesis_is_claim():
    """Order of the NLI inputs. Expected: evidence passages are premises, the claim is the hypothesis."""
    seen = {}

    def spy(premises, hypotheses):
        seen["p"], seen["h"] = premises, hypotheses
        return np.tile([0.1, 0.8, 0.1], (len(premises), 1))
    NLIVerifier(predictor=spy).verify("the claim", ["evidence 1", "evidence 2"])
    assert seen == {"p": ["evidence 1", "evidence 2"], "h": ["the claim", "the claim"]}


def test_no_premises_returns_empty_without_loading_model():
    """No evidence. Expected: empty result and the large model is never loaded."""
    v = NLIVerifier()
    assert v.verify("claim", []) == [] and v._model is None


def test_label_order_constant():
    """Label order. Expected: (entailment, neutral, contradiction)."""
    assert LABELS == ("entailment", "neutral", "contradiction")


@pytest.fixture(scope="module")
def real_nli():
    return NLIVerifier()


@pytest.mark.slow
def test_real_model_label_order_is_read_from_config(real_nli):
    """Real XLM-R model. Expected: label order taken from the model config matches LABELS."""
    real_nli._load()
    id2label = {int(i): l.lower() for i, l in real_nli._model.config.id2label.items()}
    assert [id2label[i] for i in real_nli._order] == list(LABELS)


@pytest.mark.slow
@pytest.mark.parametrize("premise, hypothesis, expected", [
    ("The Eiffel Tower is a wrought-iron tower in Paris, France.", "The Eiffel Tower is in Paris.", "entailment"),
    ("The Eiffel Tower is a wrought-iron tower in Paris, France.", "The Eiffel Tower is in London.", "contradiction"),
    ("Kementerian Kewangan menafikan harga RON95 akan dinaikkan; harga kekal RM2.05 seliter.",
     "Harga RON95 akan dinaikkan esok.", "contradiction"),
    ("Menteri Kesihatan mengesahkan vaksin itu selamat digunakan oleh kanak-kanak.",
     "Vaksin itu selamat untuk kanak-kanak.", "entailment"),
    ("The minister confirmed the vaccine is safe for children.", "Vaksin itu selamat untuk kanak-kanak.",
     "entailment"),                                                       # cross-lingual
])
def test_real_model_on_clear_english_malay_and_cross_lingual_pairs(real_nli, premise, hypothesis, expected):
    """Real XLM-R on clear EN, MS and cross-lingual pairs. Expected: the hand-labelled NLI label."""
    assert real_nli.verify(hypothesis, [premise])[0].label == expected


# ---------------------------------------------------------------- NLI v2: fewer false contradictions
from src.nli.verifier import weighted_support  # noqa: E402


def test_weighted_support_keeps_fact_checker_contradictions():
    """A contradiction from a fact-check source with contradiction_weight 0.25. Expected: full weight (-0.85)."""
    r = NLIResult("contradiction", 0.05, 0.05, 0.9)
    assert weighted_support(r, "sebenarnya", 0.25) == -0.85
    assert weighted_support(r, "google_factcheck", 0.25) == -0.85


def test_weighted_support_downweights_general_source_contradictions():
    """The same contradiction from Wikipedia with weight 0.25. Expected: 0.05 - 0.25 * 0.9 = -0.175;
    an entailment from news is barely changed (0.9 - 0.25 * 0.05 = 0.8875)."""
    assert weighted_support(NLIResult("contradiction", 0.05, 0.05, 0.9), "wikipedia", 0.25) == -0.175
    assert weighted_support(NLIResult("entailment", 0.9, 0.05, 0.05), "google_news", 0.25) == 0.8875


def test_weight_one_gives_the_original_support():
    """contradiction_weight = 1 (v1). Expected: exactly NLIResult.support for every source."""
    r = NLIResult("contradiction", 0.2, 0.1, 0.7)
    for source in ("wikipedia", "google_news", "sebenarnya"):
        assert weighted_support(r, source, 1.0) == r.support


# ---------------------------------------------------------------- NLI v2: rating-aware fact-checks
from src.nli.verifier import factcheck_support  # noqa: E402


def _directional_stub(premises, hypotheses):
    """Entailment only when the premise contains every word of the hypothesis (one direction)."""
    rows = []
    for p, h in zip(premises, hypotheses):
        rows.append([0.9, 0.05, 0.05] if set(h.lower().split()) <= set(p.lower().split()) else [0.05, 0.9, 0.05])
    return np.array(rows)


def test_factcheck_support_applies_the_rating_when_the_claims_match():
    """Article claim with an extra detail; the fact-checked claim is its core; rating False (-1).
    Expected: matched through the article-claim -> fact-checked-claim direction, support = -0.9."""
    v = NLIVerifier(predictor=_directional_stub)
    claim = "experts warn 5g towers spread the coronavirus"
    assert factcheck_support(v, claim, "5g towers spread the coronavirus", -1) == -0.9


def test_factcheck_support_is_weak_for_a_different_claim():
    """A fact-check about a different claim. Expected: no entailment either way, support only -0.05."""
    v = NLIVerifier(predictor=_directional_stub)
    assert factcheck_support(v, "garlic cures covid", "hot water kills the virus", -1) == -0.05


def test_factcheck_support_none_without_direction_or_claim():
    """Mixed rating (sign 0) or no reviewed claim. Expected: None, so the passage NLI is used instead."""
    v = NLIVerifier(predictor=_directional_stub)
    assert factcheck_support(v, "a b", "a b", 0) is None
    assert factcheck_support(v, "a b", "", -1) is None
