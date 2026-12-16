"""Shared helpers for the model-training notebooks."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier

from src.config import RANDOM_STATE, TFIDF_PARAMS

# TF-IDF configurations compared in notebooks 03 and 06 (Section 2)
FEATURE_CONFIGS = {
    "5k":             dict(TFIDF_PARAMS),
    "50k_sublinear":  dict(max_features=50_000,  ngram_range=(1, 2), min_df=5, max_df=0.9, sublinear_tf=True),
    "200k_sublinear": dict(max_features=200_000, ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True),
}

MODEL_NAMES = ["Logistic Regression", "Random Forest", "Naive Bayes", "Gradient Boosting"]


def make_model(name, **params):
    """Model with its default settings, optionally overridden by params."""
    if name == "Logistic Regression":
        return LogisticRegression(**{"max_iter": 2000, **params})
    if name == "Random Forest":
        return RandomForestClassifier(**{"random_state": RANDOM_STATE, "n_jobs": -1, **params})
    if name == "Naive Bayes":
        return MultinomialNB(**params)
    if name == "Gradient Boosting":
        # XGBoost: histogram-based gradient boosting, multi-threaded, native sparse input.
        # max_cached_hist_node caps histogram memory (the default tried to allocate 17 GB with
        # deep trees on 5k features). It only affects caching; the trees are identical.
        return XGBClassifier(**{"tree_method": "hist", "n_jobs": -1, "random_state": RANDOM_STATE,
                                "eval_metric": "logloss", "max_cached_hist_node": 64, **params})
    raise ValueError(name)


def fit_tfidf(config, train_texts, *other_texts):
    """Fit TF-IDF on train_texts only, then transform the other text sets."""
    vec = TfidfVectorizer(**config)
    X_train = vec.fit_transform(train_texts)
    return (X_train, *[vec.transform(t) for t in other_texts])


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "accuracy":       accuracy_score(y, pred),
        "precision_fake": precision_score(y, pred, pos_label=0),
        "recall_fake":    recall_score(y, pred, pos_label=0),
        "f1_fake":        f1_score(y, pred, pos_label=0),
        "f1_macro":       f1_score(y, pred, average="macro"),
    }
