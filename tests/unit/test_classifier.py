"""Unit tests: content classifier [A] (src/classifier/predictor.py).

Logic is tested with a tiny pipeline trained here; the saved English and Malay models are
checked separately (slow).
"""
import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.classifier.predictor import ContentClassifier
from src.config import CLASSIFIER_FILES


@pytest.fixture
def toy_model_file(tmp_path):
    texts = ["official report confirmed", "minister confirmed report", "shocking secret hoax", "secret hoax shocking truth"]
    labels = [1, 1, 0, 0]                                  # 1 = real, 0 = fake
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(C=10))]).fit(texts, labels)
    path = tmp_path / "toy.joblib"
    joblib.dump(pipe, path)
    return path


@pytest.fixture
def toy_classifier(toy_model_file):
    return ContentClassifier(model_files={"en": toy_model_file}, preprocessors={"en": str.lower})


def test_predicts_probability_of_real(toy_classifier):
    """Toy model on a real-style and a fake-style text. Expected: P(real) above 0.5 for the first, below for the second; labels and preprocessing applied."""
    real = toy_classifier.predict("Official REPORT confirmed", "en")
    fake = toy_classifier.predict("shocking secret hoax", "en")
    assert 0 <= fake.p_real < 0.5 < real.p_real <= 1
    assert real.label == "real" and fake.label == "fake"
    assert real.processed_text == "official report confirmed"


def test_explanation_lists_terms_in_both_directions(toy_classifier):
    """Explanation for 'official secret'. Expected: 'official' listed as pushing towards real, 'secret' towards fake."""
    r = toy_classifier.predict("official secret", "en")
    assert [t for t, _ in r.top_terms["real"]] == ["official"]
    assert [t for t, _ in r.top_terms["fake"]] == ["secret"]


def test_unknown_words_give_empty_explanation(toy_classifier):
    """Text with no known words. Expected: empty explanation lists (no crash)."""
    r = toy_classifier.predict("zzz qqq", "en")
    assert r.top_terms == {"real": [], "fake": []}


def test_unsupported_or_missing_language_returns_none(toy_model_file, tmp_path):
    """Malay model file missing and an unsupported language. Expected: only 'en' available; predict returns None for the others."""
    clf = ContentClassifier(model_files={"en": toy_model_file, "ms": tmp_path / "missing.joblib"},
                            preprocessors={"en": str.lower, "ms": str.lower})
    assert clf.available_languages() == ["en"]
    assert clf.predict("anything", "ms") is None
    assert clf.predict("anything", "other") is None


def test_model_is_loaded_once_and_cached(toy_classifier):
    """Two predictions. Expected: the model object is loaded once and reused."""
    toy_classifier.predict("official", "en")
    first = toy_classifier._models["en"]
    toy_classifier.predict("secret", "en")
    assert toy_classifier._models["en"] is first


@pytest.mark.slow
@pytest.mark.parametrize("lang", ["en", "ms"])
def test_saved_system_models_load_and_are_tfidf_logistic_regression(lang):
    """Saved EN/MS system models. Expected: Pipeline(tfidf -> LogisticRegression) with classes [0, 1]."""
    pipe = joblib.load(CLASSIFIER_FILES[lang])
    assert list(pipe.named_steps) == ["tfidf", "clf"]
    assert isinstance(pipe.named_steps["clf"], LogisticRegression)
    assert list(pipe.classes_) == [0, 1]


@pytest.mark.slow
def test_saved_english_model_scores_wire_style_text_as_real():
    """Saved English model on a Reuters-style sentence. Expected: P(real) > 0.5 (documents the WELFake source-style bias)."""
    r = ContentClassifier().predict("WASHINGTON (Reuters) - The U.S. Senate on Tuesday passed a spending bill, "
                                    "officials said.", "en")
    assert r.p_real > 0.5


# ---------------------------------------------------------------- classifier versions (v2)
from src.classifier.predictor import PREPROCESSORS  # noqa: E402
from src.config import CLASSIFIER_VERSIONS  # noqa: E402


def test_original_version_uses_the_original_models_and_preprocessing():
    """ContentClassifier(version='original'). Expected: the original model files and preprocess() functions."""
    c = ContentClassifier(version="original")
    assert c.model_files == CLASSIFIER_FILES
    assert c.preprocessors == {"en": PREPROCESSORS["en"], "ms": PREPROCESSORS["ms"]}


def test_improved_version_uses_the_new_models_and_their_preprocessing():
    """ContentClassifier(version='improved'). Expected: the style-removed English and cleaned-corpus Malay model
    files, each with the preprocessing it was trained with; both files exist."""
    c = ContentClassifier(version="improved")
    for lang, (path, name) in CLASSIFIER_VERSIONS["improved"].items():
        assert c.model_files[lang] == path and path.exists()
        assert c.preprocessors[lang] is PREPROCESSORS[name]
    assert c.model_files["en"] != CLASSIFIER_FILES["en"] and c.model_files["ms"] != CLASSIFIER_FILES["ms"]


def test_improved_english_model_ignores_wire_formatting():
    """A fake-style sentence with and without a Reuters dateline. Expected: the original model's P rises with the
    dateline; the improved model's P is unchanged (the dateline is removed before it sees the text)."""
    text = "Shocking secret plan revealed: the government is hiding the truth from you, insiders say."
    wire = "WASHINGTON (Reuters) - " + text
    orig, new = ContentClassifier(version="original"), ContentClassifier(version="improved")
    assert orig.predict(wire, "en").p_real > orig.predict(text, "en").p_real
    assert new.predict(wire, "en").p_real == new.predict(text, "en").p_real


def test_unknown_classifier_version_rejected():
    """Unknown version name. Expected: ValueError."""
    with pytest.raises(ValueError):
        ContentClassifier(version="v9")
