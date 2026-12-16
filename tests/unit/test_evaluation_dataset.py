"""Unit: the all-published evaluation dataset (scripts/evaluation/build_evaluation_set.py) and the final settings
of notebook 15."""
import json

import pandas as pd
import pytest

from scripts.evaluation import build_evaluation_set as b
from src.config import ROOT
from src.retrieval.retriever import EvidenceRetriever

DATASET = ROOT / "data" / "eval" / "evaluation_articles.csv"


def post(title, html):
    return {"title": title, "html": html, "link": "https://sebenarnya.my/x/", "date": "2018-01-01T00:00:00"}


def test_hoax_item_keeps_the_claim_and_drops_the_correction():
    """A Sebenarnya.my post with a PALSU section (fact-checker frame + claim + metadata) and a SEBENARNYA section.
    Expected: the item is the headline (no '?') plus the claim; the frame, 'kononnya', metadata lines and the
    official correction are gone."""
    p = post("Harga Beras Naik RM5 Sekilo?",
             "<p>PALSU:</p><p>Tular di media sosial dakwaan kononnya harga beras akan naik RM5 sekilo mulai esok.</p>"
             "<p>Sumber gambar: Facebook</p><p>SEBENARNYA:</p><p>KPDN menafikan dakwaan tersebut.</p>")
    item = b.hoax_item(p)
    assert item["title"] == "Harga Beras Naik RM5 Sekilo"
    assert item["text"].startswith("Harga beras akan naik RM5")
    for leaked in ("Tular", "kononnya", "Sumber gambar", "KPDN", "menafikan", "PALSU", "SEBENARNYA"):
        assert leaked not in item["text"]


def test_hoax_item_needs_a_palsu_section():
    """A newer post that only has the official explanation. Expected: not a hoax item (None)."""
    assert b.hoax_item(post("Dakwaan X Adalah Tidak Benar", "<p>SEBENARNYA:</p><p>Menurut KKM: ...</p>")) is None


@pytest.mark.parametrize("title, html", [
    ("Benarkah Harga Minyak Naik?", "<p>Menurut MOF: harga minyak kekal.</p>"),                     # question title
    ("Harga Minyak Kekal", "<p>Menurut MOF: mesej tular itu adalah palsu.</p>"),                     # debunk wording
])
def test_fact_item_rejects_debunks(title, html):
    """Official-statement candidates. Expected: a question headline or any debunk wording is rejected, so the
    real items are plain statements, not refutations of a hoax."""
    assert b.fact_item(post(title, html)) is None


def test_fact_item_keeps_a_plain_statement():
    """A 'Makluman:' announcement. Expected: kept, with the 'Makluman:' prefix and the SUMBER trailer removed."""
    item = b.fact_item(post("Makluman: Lebuhraya PLUS Beroperasi Seperti Biasa",
                            "<p>Menurut PLUS:</p><p>Semua lebuhraya beroperasi seperti biasa.</p><p>SUMBER:</p><p>FB</p>"))
    assert item["title"] == "Lebuhraya PLUS Beroperasi Seperti Biasa"
    assert "SUMBER" not in item["text"] and "beroperasi seperti biasa" in item["text"]


@pytest.fixture(scope="module")
def dataset():
    if not DATASET.exists():
        pytest.skip("evaluation dataset not built")
    return pd.read_csv(DATASET).fillna({"title": ""})


def test_dataset_is_all_published_and_balanced(dataset):
    """The saved dataset. Expected: 345 unique articles, no article written for the evaluation, every row has a
    source, both splits contain every subset/label group, and Malay has published fakes."""
    assert len(dataset) == 345 and dataset.id.is_unique
    assert set(dataset.subset) == {"politifact", "my_en_news", "my_ms_news", "sebenarnya"}
    assert dataset.source.notna().all() and (dataset.source.str.len() > 0).all()
    counts = dataset.groupby(["subset", "label", "split"]).size().unstack()
    assert (counts.min(axis=1) >= 12).all()
    assert ((dataset.lang == "ms") & (dataset.label == 0)).sum() == 24
    assert dataset.n_words.min() >= 50


def test_hoax_items_do_not_reveal_their_label(dataset):
    """Malay fakes from Sebenarnya.my. Expected: none contains the rating ("PALSU:", "adalah palsu", "tidak benar"),
    the correction header or the fact-checker's "kononnya" ("supposedly"). The bare word "palsu" may appear inside
    a quoted viral message (ms-hoax-16: "Tidak mereka-reka berita palsu"), which is hoax content, not a label."""
    hoax = dataset[(dataset.subset == "sebenarnya") & (dataset.label == 0)]
    text = (hoax.title + " " + hoax.text).str.lower()
    for word in ("palsu:", "adalah palsu", "sebenarnya:", "tidak benar", "kononnya", "kononya", "sumber gambar"):
        assert not text.str.contains(word, regex=False).any(), word


def test_removed_debunk_strategy_is_rejected():
    """Retrieval strategy v3 (debunk channel) was removed. Expected: ValueError."""
    with pytest.raises(ValueError):
        EvidenceRetriever([], use_cache=False, strategy="v3")
