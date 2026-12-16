"""The fallback system: Version 2 with its earlier settings (test 72.3%, notebook 15).

reports/fallback/v2_fallback.json records its settings and the SHA-256 of its model files. These tests fail if any of
them changes, so new experiments cannot overwrite the fallback by accident.
"""
import hashlib
import json

from src import config

RECORD = json.loads((config.ROOT / "reports" / "fallback" / "v2_fallback.json").read_text())


def test_fallback_fusion_settings_are_unchanged():
    """config.SYSTEM_VERSIONS["v2"]. Expected: the fusion settings, retrieval and NLI recorded for the fallback."""
    v2 = config.SYSTEM_VERSIONS[RECORD["system_version"]]
    assert v2["fusion"] == RECORD["fusion"] == config.FUSION_PARAMS_V2
    assert v2["classifier"] == RECORD["classifier_version"] and v2["retrieval"] == RECORD["retrieval"]
    nli = config.NLI_VERSIONS[v2["nli"]]
    assert {k: nli[k] for k in ("model", "tokenizer", "contradiction_weight", "rating_aware")} == \
           {k: RECORD["nli"][k] for k in ("model", "tokenizer", "contradiction_weight", "rating_aware")}


def test_fallback_model_files_are_unchanged():
    """The two classifier files of the fallback. Expected: same paths, preprocessing and SHA-256 as recorded."""
    spec = config.CLASSIFIER_VERSIONS[RECORD["classifier_version"]]
    for lang, rec in RECORD["classifier_files"].items():
        path, preprocessing = spec[lang]
        assert path == config.ROOT / rec["file"] and preprocessing == rec["preprocessing"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"], f"{rec['file']} was changed"


def test_fallback_record_holds_the_notebook_15_result():
    """The recorded result. Expected: 124 of 172 dev articles and 72.3% test accuracy (reports/v4/final_results.csv)."""
    r = RECORD["results_on_evaluation_dataset"]
    assert (r["dev_correct"], r["dev_articles"], r["test_articles"]) == (124, 172, 173)
    assert round(r["test_accuracy"], 3) == 0.723
