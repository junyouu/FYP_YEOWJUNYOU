"""Content-based classifier [A]: TF-IDF + Logistic Regression, one model per language.

The language detector decides which model is used. Each saved pipeline is
``Pipeline([("tfidf", TfidfVectorizer), ("clf", LogisticRegression)])`` trained on
preprocessed text, so the matching preprocessing function is applied first.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np

from src.config import CLASSIFIER_VERSION, CLASSIFIER_VERSIONS, LABEL_REAL


def _english_preprocess(text):
    from src.preprocessing.english import preprocess
    return preprocess(text)


def _malay_preprocess(text):
    from src.preprocessing.malay import preprocess
    return preprocess(text)


def _english_styleless_preprocess(text):
    from src.preprocessing.english import preprocess_styleless
    return preprocess_styleless(text)


def _malay_clean_preprocess(text):
    from src.preprocessing.malay import preprocess_clean
    return preprocess_clean(text)


# preprocessing name (config.CLASSIFIER_VERSIONS) -> function
PREPROCESSORS = {"en": _english_preprocess, "ms": _malay_preprocess,
                 "en_styleless": _english_styleless_preprocess, "ms_clean": _malay_clean_preprocess}
DEFAULT_PREPROCESSORS = {"en": _english_preprocess, "ms": _malay_preprocess}


@dataclass
class ClassifierResult:
    lang: str
    p_real: float                 # P in the fusion formula
    label: str                    # "real" or "fake" at the 0.5 cut-off
    processed_text: str
    top_terms: dict = field(default_factory=dict)   # words pushing towards real / fake


class ContentClassifier:
    def __init__(self, model_files: dict[str, Path] | None = None,
                 preprocessors: dict[str, Callable[[str], str]] | None = None, version: str = CLASSIFIER_VERSION):
        """version: "original" or "improved" (config.CLASSIFIER_VERSIONS). model_files / preprocessors
        override it (tests)."""
        if version not in CLASSIFIER_VERSIONS:
            raise ValueError(f"version must be one of {list(CLASSIFIER_VERSIONS)}")
        self.version = version
        spec = CLASSIFIER_VERSIONS[version]
        self.model_files = dict(model_files or {lang: path for lang, (path, _) in spec.items()})
        self.preprocessors = dict(preprocessors or {lang: PREPROCESSORS[name] for lang, (_, name) in spec.items()})
        self._models = {}

    def available_languages(self) -> list[str]:
        return [l for l, p in self.model_files.items() if Path(p).exists() and l in self.preprocessors]

    def _model(self, lang):
        if lang not in self._models:
            self._models[lang] = joblib.load(self.model_files[lang])
        return self._models[lang]

    def predict(self, text: str, lang: str, n_terms: int = 5) -> ClassifierResult | None:
        """Probability that the claim is real. None if no model exists for this language."""
        if lang not in self.available_languages():
            return None
        pipe = self._model(lang)
        processed = self.preprocessors[lang](text)
        proba = pipe.predict_proba([processed])[0]
        p_real = float(proba[list(pipe.classes_).index(LABEL_REAL)])
        return ClassifierResult(lang=lang, p_real=round(p_real, 4), label="real" if p_real >= 0.5 else "fake",
                                processed_text=processed, top_terms=self.explain(pipe, processed, n_terms))

    @staticmethod
    def explain(pipe, processed: str, n: int = 5) -> dict:
        """Terms with the largest TF-IDF x coefficient contribution in each direction."""
        tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
        if not hasattr(clf, "coef_"):
            return {}
        x = tfidf.transform([processed]).tocoo()
        if x.nnz == 0:
            return {"real": [], "fake": []}
        sign = 1 if list(clf.classes_).index(LABEL_REAL) == 1 else -1   # coef_ points to classes_[1]
        contrib = x.data * clf.coef_[0, x.col] * sign
        vocab = tfidf.get_feature_names_out()
        order = np.argsort(contrib)
        real = [(vocab[x.col[i]], round(float(contrib[i]), 3)) for i in order[::-1][:n] if contrib[i] > 0]
        fake = [(vocab[x.col[i]], round(float(contrib[i]), 3)) for i in order[:n] if contrib[i] < 0]
        return {"real": real, "fake": fake}
