"""Unit tests: outputs of the preprocessing scripts (scripts/preprocessing/*).

These check the saved artefacts rather than re-running the scripts: labels, the
train/test split, and that every TF-IDF vectoriser was fitted on the training split only.
"""
import joblib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, IFFY_CSV, MODELS, RANDOM_STATE, TEST_SIZE, TFIDF_PARAMS

DATASETS = {"welfake": "combined_norm", "malay": "text_norm"}


@pytest.fixture(scope="module", params=list(DATASETS))
def dataset(request):
    name = request.param
    df = pd.read_csv(DATA_PROCESSED / f"{name}_preprocessed.csv", usecols=[DATASETS[name], "label", "split"])
    return name, df


def test_labels_are_binary_real1_fake0(dataset):
    """Saved dataset labels. Expected: only 0 (fake) and 1 (real)."""
    _, df = dataset
    assert set(df.label.unique()) == {0, 1}


def test_split_is_80_20_and_stratified(dataset):
    """Saved train/test split. Expected: 20% test (within 0.1 pp) and the same real share in both splits (within 0.2 pp)."""
    _, df = dataset
    assert set(df.split.unique()) == {"train", "test"}
    assert abs((df.split == "test").mean() - TEST_SIZE) < 0.001
    real_share = df.groupby("split").label.mean()
    assert abs(real_share["train"] - real_share["test"]) < 0.002


def test_no_empty_texts(dataset):
    """Preprocessed texts. Expected: no empty article after cleaning."""
    name, df = dataset
    assert df[DATASETS[name]].fillna("").str.strip().str.len().min() > 0


def test_saved_matrices_match_split_sizes(dataset):
    """Saved TF-IDF matrices and label arrays. Expected: row counts equal the split sizes; 5,000 columns."""
    name, df = dataset
    X_tr = sp.load_npz(DATA_PROCESSED / f"{name}_X_train_tfidf.npz")
    X_te = sp.load_npz(DATA_PROCESSED / f"{name}_X_test_tfidf.npz")
    y_tr = np.load(DATA_PROCESSED / f"{name}_y_train.npy")
    y_te = np.load(DATA_PROCESSED / f"{name}_y_test.npy")
    assert X_tr.shape[0] == len(y_tr) == (df.split == "train").sum()
    assert X_te.shape[0] == len(y_te) == (df.split == "test").sum()
    assert X_tr.shape[1] == X_te.shape[1] == TFIDF_PARAMS["max_features"]


def test_split_is_reproducible_from_the_seed(dataset):
    """Re-run the scripts' split (seed 42, stratified).
    Expected: exactly the saved train/test assignment and label arrays."""
    name, df = dataset
    tr, te = train_test_split(np.arange(len(df)), test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df.label)
    assert (df.split.iloc[tr] == "train").all() and (df.split.iloc[te] == "test").all()
    assert (np.load(DATA_PROCESSED / f"{name}_y_train.npy") == df.label.values[tr]).all()
    assert (np.load(DATA_PROCESSED / f"{name}_y_test.npy") == df.label.values[te]).all()


@pytest.mark.slow
def test_vectoriser_was_fitted_on_training_split_only(dataset):
    """Refit TF-IDF on the training split only.
    Expected: identical vocabulary and IDF to the saved vectoriser (it never saw the test split: no leakage)."""
    name, df = dataset
    saved = joblib.load(MODELS / f"{name}_tfidf_vectorizer.joblib")
    refit = TfidfVectorizer(**TFIDF_PARAMS).fit(df.loc[df.split == "train", DATASETS[name]].fillna(""))
    assert saved.vocabulary_ == refit.vocabulary_
    assert np.allclose(saved.idf_, refit.idf_)


def test_iffy_lookup_table():
    """Iffy News credibility table. Expected: expected columns, no missing values, lower-case unique domains, scores in [0, 1]."""
    df = pd.read_csv(IFFY_CSV)
    assert list(df.columns) == ["Domain", "MBFC Fact", "MBFC Bias", "Score", "Lang", "URL"]
    assert df[["Domain", "Score", "Lang", "URL"]].notna().all().all()
    assert (df.Domain == df.Domain.str.lower().str.strip()).all()
    assert not df.Domain.duplicated().any()
    assert df.Score.between(0, 1).all()
