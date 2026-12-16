"""Unit tests: the experimental "clauses" NLI option (src/nli/clauses.py, verify_readings in src/nli/verifier.py).
To remove with the experiment: delete this file."""
import numpy as np
import pytest

from src import config
from src.nli.clauses import main_clause
from src.nli.verifier import NLIVerifier, verify_readings

EDGE = ("Nearly two-thirds of US imports from Malaysia could qualify for tariff exemptions as tech exports surge, "
        "but the trade-off is greater reliance on global tech demand, PublicInvest Research said.")


@pytest.mark.parametrize("claim, lang, expected", [
    (EDGE, "en", "Nearly two-thirds of US imports from Malaysia could qualify for tariff exemptions as tech exports surge"),
    ("This was largely driven by stronger technology exports rather than additional tariff concessions from the US, "
     "PublicInvest said in a thematic report on Tuesday.", "en",
     "This was largely driven by stronger technology exports rather than additional tariff concessions from the US"),
    ("According to the National Hurricane Center, Irma had sustained winds of 185 miles per hour.", "en",
     "Irma had sustained winds of 185 miles per hour"),
    ("The bridge was opened in 1998, which made it the longest in the region.", "en", "The bridge was opened in 1998"),
    ("Kerajaan akan menaikkan harga RON95 esok kepada RM3.50 seliter, katanya.", "ms",
     "Kerajaan akan menaikkan harga RON95 esok kepada RM3.50 seliter"),
    ("Harga minyak akan naik minggu depan tetapi kerajaan akan memberi subsidi tambahan kepada rakyat.", "ms",
     "Harga minyak akan naik minggu depan"),
])
def test_main_clause_drops_attribution_and_side_clauses(claim, lang, expected):
    """A trailing attribution, a leading "According to X," and a "but/which/tetapi" clause.
    Expected: only the main clause is left."""
    assert main_clause(claim, lang) == expected


@pytest.mark.parametrize("claim", [
    "Obama said he would ban the pledge of allegiance.",          # reported speech: the speaker is part of the claim
    "While the minister denied it, the price of eggs rose this week.",   # marker at the start: nothing to cut
    "Eggs cost more, but not much.",                              # main clause under 5 words
    "Over 65% of US imports from Malaysia matched the proposed tariff exemption list, up from 49.7% a year earlier.",
])
def test_main_clause_keeps_claim_when_nothing_safe_to_cut(claim):
    """Claims with no safe cut. Expected: returned unchanged."""
    assert main_clause(claim, "en") == claim


def test_readings_keep_the_least_neutral(stub_nli):
    """The full claim is neutral to a short headline, its main clause is supported, and an unrelated passage is
    neutral every way. Expected: the headline is read via the main clause (entailment); the unrelated passage stays
    neutral with the plain claim reading (ties keep the first reading)."""
    def nli(premises, hypotheses):
        out = []
        for p, h in zip(premises, hypotheses):
            if "trade-off" not in h and "imports" in h and "imports" in p:
                out.append([0.95, 0.03, 0.02])
            else:
                out.append([0.01, 0.98, 0.01])
        return np.array(out)

    r = verify_readings(NLIVerifier(predictor=nli), EDGE, ["Two-thirds of US imports from Malaysia escape tariffs",
                                                           "Bananas are yellow"], "en")
    (res0, reading0, text0), (res1, reading1, _) = r
    assert res0.label == "entailment" and reading0 == "main_clause" and "trade-off" not in text0
    assert res1.label == "neutral" and reading1 == "claim"


def test_reversed_reading_swaps_premise_and_hypothesis():
    """verify_reversed. Expected: the claim is the premise and the passage the hypothesis."""
    seen = {}

    def spy(premises, hypotheses):
        seen["p"], seen["h"] = premises, hypotheses
        return np.tile([0.1, 0.8, 0.1], (len(premises), 1))

    NLIVerifier(predictor=spy).verify_reversed("the claim", ["passage one", "passage two"])
    assert seen == {"p": ["the claim", "the claim"], "h": ["passage one", "passage two"]}


def test_final_uses_the_clause_readings_and_v3_does_not():
    """Config. Expected: the default (final) uses the "clauses" NLI option, v3 uses v2's NLI, which has no reading
    options; both use the same classifier."""
    fin, v3 = config.SYSTEM_VERSIONS["final"], config.SYSTEM_VERSIONS["v3"]
    assert config.SYSTEM_VERSION == "final" and fin["nli"] == "clauses" and v3["nli"] == "v2"
    assert fin["classifier"] == v3["classifier"] == "malay_hoax"
    assert "main_clause" not in config.NLI_VERSIONS["v2"] and "both_directions" not in config.NLI_VERSIONS["v2"]


def test_near_tie_prefers_the_simpler_reading():
    """Main clause neutral 0.007, reversed neutral 0.005 (the Edge headline case). Expected: main_clause is kept,
    being within READING_TIE of the least neutral and earlier in the order."""
    def nli(premises, hypotheses):
        out = []
        for p, h in zip(premises, hypotheses):
            if p == EDGE:                                   # reversed
                out.append([0.988, 0.005, 0.007])
            elif "trade-off" in h:                          # whole claim
                out.append([0.0005, 0.9994, 0.0001])
            else:                                           # main clause
                out.append([0.993, 0.007, 0.0005])
        return np.array(out)

    (res, reading, _), = verify_readings(NLIVerifier(predictor=nli), EDGE, ["Two-thirds of exports escape tariffs"], "en")
    assert reading == "main_clause" and res.label == "entailment"
