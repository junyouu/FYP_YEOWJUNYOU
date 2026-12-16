"""Unit tests: shared training helpers (src/training/common.py) used by notebooks 01-06."""
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier

from src.training.common import FEATURE_CONFIGS, MODEL_NAMES, evaluate, fit_tfidf, make_model


def test_model_names_are_the_four_compared_models():
    """Model list used by the notebooks. Expected: LR, RF, NB, Gradient Boosting."""
    assert MODEL_NAMES == ["Logistic Regression", "Random Forest", "Naive Bayes", "Gradient Boosting"]


@pytest.mark.parametrize("name, cls", [("Logistic Regression", LogisticRegression),
                                       ("Random Forest", RandomForestClassifier),
                                       ("Naive Bayes", MultinomialNB), ("Gradient Boosting", XGBClassifier)])
def test_make_model_returns_the_right_estimator(name, cls):
    """Model factory. Expected: the matching scikit-learn / XGBoost class for each name."""
    assert isinstance(make_model(name), cls)


def test_make_model_defaults_and_overrides():
    """Defaults and overrides. Expected: LR max_iter 2000, C override applied, RF seed 42, XGBoost memory cap 64."""
    assert make_model("Logistic Regression").max_iter == 2000
    assert make_model("Logistic Regression", C=30).C == 30
    assert make_model("Random Forest").random_state == 42
    gb = make_model("Gradient Boosting", n_estimators=10)
    assert gb.n_estimators == 10 and gb.get_params()["max_cached_hist_node"] == 64


def test_make_model_rejects_unknown_name():
    """Unknown model name ('Decision Tree'). Expected: ValueError."""
    with pytest.raises(ValueError):
        make_model("Decision Tree")


def test_feature_configs():
    """TF-IDF configurations. Expected: 5k, 50k sublinear and 200k sublinear as specified."""
    assert FEATURE_CONFIGS["5k"]["max_features"] == 5000
    assert FEATURE_CONFIGS["50k_sublinear"]["sublinear_tf"] is True
    assert FEATURE_CONFIGS["200k_sublinear"]["max_features"] == 200_000


def test_fit_tfidf_learns_vocabulary_from_training_texts_only():
    """TF-IDF fitted on 3 training texts, applied to unseen words. Expected: 3 features; test row has no non-zero values (no leakage)."""
    train = ["apple banana apple", "banana cherry", "apple cherry banana"]
    test = ["durian durian elephant"]                       # words never seen in training
    X_tr, X_te = fit_tfidf(dict(min_df=1), train, test)
    assert X_tr.shape == (3, 3) and X_te.shape == (1, 3)
    assert X_te.nnz == 0                                    # unseen test words get no feature


def test_evaluate_uses_fake_as_positive_class():
    """Metrics on fixed predictions. Expected: accuracy 0.75, fake precision 0.5, fake recall 1.0."""
    class Fixed:
        def predict(self, X):
            return np.array([0, 0, 1, 1])
    y = np.array([0, 1, 1, 1])                              # 1 fake, 3 real
    m = evaluate(Fixed(), None, y)
    assert m["accuracy"] == 0.75
    assert m["precision_fake"] == 0.5 and m["recall_fake"] == 1.0
    assert 0 < m["f1_macro"] < 1
