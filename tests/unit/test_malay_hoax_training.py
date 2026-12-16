"""Unit: the Sebenarnya.my training data for the Malay classifier (scripts/preprocessing/build_sebenarnya_training.py)
and the candidate system of notebook 16 (config "v3", named "malay_hoax" until 2026-12-14)."""
import json
import re

import pandas as pd

from scripts.evaluation.build_evaluation_set import DEBUNK_WORDS
from scripts.preprocessing import build_sebenarnya_training as b
from src import config

TRAIN = config.DATA_PROCESSED / "sebenarnya_training.csv"
EVAL = config.ROOT / "data" / "eval" / "evaluation_articles.csv"
CANDIDATE = config.ROOT / "reports" / "v5" / "candidate_params.json"


def post(title, html, date="2018-01-01T00:00:00"):
    return {"title": title, "html": html, "link": "https://sebenarnya.my/x/", "date": date}


def test_explanation_item_keeps_the_official_explanation_only():
    """A PENJELASAN post: fact-checker opening line, metadata, 'Menurut kenyataan X:' line, then the explanation.
    Expected: only the explanation; no title (the title is the rumour), no frame, no metadata, no lead line."""
    p = post("Tol Percuma Di Lebuhraya MEX?",
             "<p>PENJELASAN:</p><p>MESB memperjelaskan laporan bahawa tol percuma sepertimana yang tular.</p>"
             "<p>Sumber gambar: Facebook</p><p>Menurut kenyataan MESB:</p>"
             "<p>MESB menawarkan tol percuma bagi semua kenderaan pada 31 Ogos.</p>")
    item = b.explanation_item(p)
    assert item == {"title": "", "text": "MESB menawarkan tol percuma bagi semua kenderaan pada 31 Ogos."}


def test_explanation_item_needs_the_fact_checker_opening():
    """A PENJELASAN post whose first paragraph is not the 'memperjelaskan ...' frame. Expected: None."""
    assert b.explanation_item(post("X?", "<p>PENJELASAN:</p><p>Harga minyak kekal.</p><p>Lagi.</p>")) is None


def test_statement_item_drops_the_republishing_frame():
    """A plain official statement starting 'Menurut kenyataan Kementerian Kewangan (MOF):'. Expected: that line is
    removed and the statement kept."""
    p = post("Harga Diesel Minggu Ini", "<p>Menurut kenyataan Kementerian Kewangan (MOF):</p>"
                                        "<p>Harga runcit diesel kekal RM2.15 seliter minggu ini.</p>")
    assert b.statement_item(p)["text"] == "Harga runcit diesel kekal RM2.15 seliter minggu ini."


def test_training_data_holds_out_the_evaluation_dataset():
    """The saved training data against the evaluation dataset (dev and test). Expected: no evaluation post, and no
    item as similar to a Malay evaluation article as the near-duplicate threshold."""
    train = pd.read_csv(TRAIN)
    ev = pd.read_csv(EVAL).fillna({"url": ""})
    eval_posts = {u.rstrip("/").rsplit("/", 1)[-1] for u in ev.url if "sebenarnya.my" in u}
    assert len(eval_posts) == 49
    assert not train.slug.isin(eval_posts).any()
    assert (train.eval_text_sim < b.EVAL_TEXT_SIM).all()
    assert not train.text.duplicated().any()


def test_training_data_classes_match_in_era_and_framing():
    """The saved training data. Expected: hoaxes are fake (0), explanations and statements real (1); everything is
    from 2020 or earlier; real items are at most 40 words and contain no debunk wording."""
    train = pd.read_csv(TRAIN)
    assert set(train[train.kind == "hoax"].label) == {0}
    assert set(train[train.kind != "hoax"].label) == {1}
    assert (train.date.str[:4] <= b.LAST_YEAR).all()
    real = train[train.label == 1]
    assert (real.text.str.split().str.len() <= b.REAL_WORDS).all()
    assert not real.text.map(lambda t: bool(DEBUNK_WORDS.search(t))).any()
    assert not real.text.str.contains(r"(?i)^(Menurut|Merujuk) (kenyataan|kenytaan)\b", regex=True).any()


def test_candidate_classifier_changes_only_the_malay_model():
    """CLASSIFIER_VERSIONS["malay_hoax"]. Expected: the English model and preprocessing of Version 2; a new Malay
    model file (exists) with Version 2's Malay preprocessing; Version 2's own Malay file is not reused."""
    hoax, improved = config.CLASSIFIER_VERSIONS["malay_hoax"], config.CLASSIFIER_VERSIONS["improved"]
    assert hoax["en"] == improved["en"]
    assert hoax["ms"][1] == improved["ms"][1] and hoax["ms"][0] != improved["ms"][0] and hoax["ms"][0].exists()


def test_candidate_fusion_matches_the_dev_tuning_and_its_single_test_run():
    """SYSTEM_VERSIONS["v3"] against reports/v5/candidate_params.json. Expected: the fusion settings tuned
    on dev in notebook 16, Version 2's retrieval and NLI, and the one test run of notebook 17 (128 of 173)."""
    cand = json.loads(CANDIDATE.read_text())
    spec = config.SYSTEM_VERSIONS["v3"]
    f, tuned = spec["fusion"], cand["fusion"]
    assert (spec["classifier"], spec["retrieval"], spec["nli"]) == ("malay_hoax", "v2", "v2")
    assert (f["w1"], f["w2"], f["aggregation"], f["min_similarity"], f["similarity_power"]) == (
        tuned["FUSION_W1"], tuned["FUSION_W2"], tuned["CLAIM_AGGREGATION"], tuned["EVIDENCE_MIN_SIMILARITY"],
        tuned["SIMILARITY_POWER"])
    assert (f["true_threshold"], f["false_threshold"], f["no_evidence_margin"]) == (
        tuned["TRUE_THRESHOLD"], tuned["FALSE_THRESHOLD"], tuned["NO_EVIDENCE_MARGIN"])
    assert cand["test_set_used"] is True and cand["test_correct"] == 128 and round(cand["test_accuracy"], 3) == 0.740
    assert "v3" in config.SYSTEM_VERSIONS     # final system 2026-12-08 to 2026-12-13; v2 is the fallback
