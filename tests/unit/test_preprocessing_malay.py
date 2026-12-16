"""Unit tests: Malay preprocessing (src/preprocessing/malay.py, report 3.5.2.4-3.5.2.5)."""
import pytest

from src.preprocessing import malay


def test_clean_text_removes_urls_digits_punctuation_and_lowercases():
    """Malay text with a URL, digits and punctuation. Expected: 'kerajaan menaikkan harga ron lihat'."""
    assert malay.clean_text("Kerajaan  MENAIKKAN harga RON95, lihat https://x.my!") == "kerajaan menaikkan harga ron lihat"


def test_stopwords_removed_without_stemming():
    """Malay stopwords ('akan', 'yang') with stemming off. Expected: 'kerajaan menaikkan harga tinggi'."""
    assert malay.normalize_text("kerajaan akan menaikkan harga yang tinggi", use_stemming=False) == \
        "kerajaan menaikkan harga tinggi"


@pytest.mark.parametrize("word, root", [("menaikkan", "naik"), ("kerajaan", "raja"), ("perbelanjaan", "belanja"),
                                        ("dibebaskan", "bebas"), ("makanan", "makan")])
def test_sastrawi_stemming(word, root):
    """Sastrawi stemmer on prefixed/suffixed words. Expected: the root word (e.g. menaikkan -> naik)."""
    assert malay.stem(word) == root


def test_set_dictionary_patch_gives_same_stems_as_original_list_dictionary():
    """Speed fix (Sastrawi dictionary stored as a set instead of a list) on five words.
    Expected: exactly the same stems as the original list-based stemmer."""
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    original = StemmerFactory().create_stemmer()          # untouched, list-based dictionary
    assert isinstance(original.delegatedStemmer.dictionary.words, list)
    assert isinstance(malay._dictionary.words, set)
    for w in ["menaikkan", "pembangunan", "keselamatan", "dipertimbangkan", "berlari"]:
        assert malay._stemmer.stem(w) == original.stem(w)


def test_preprocess_full_pipeline():
    """Full Malay preprocessing. Expected: 'raja naik harga minyak malaysia'."""
    assert malay.preprocess("Kerajaan akan menaikkan harga minyak di Malaysia") == "raja naik harga minyak malaysia"


def test_preprocess_empty_and_stopword_only_text():
    """Empty text and Malay stopwords only. Expected: empty string."""
    assert malay.preprocess("") == ""
    assert malay.preprocess("yang di dan atau") == ""


# ---------------------------------------------------------------- cleaned-corpus model (v2, notebook 11)
@pytest.mark.parametrize("raw, removed", [
    ("netflix pada malam tahun baru pic twitter com ifum31mzh0 lihat", "pic twitter com"),
    ("teman lelaki https www eonline com news terkini", "eonline com"),
    ("kenyataan itu ikuti kunci pam pada twitter pamkeynen", "pamkeynen"),
    ("dia mengambil dunia sumber link", "sumber link"),
])
def test_malay_remove_source_style_strips_translated_link_boilerplate(raw, removed):
    """Translated text with a broken link, tweet link, 'follow on Twitter' trailer or 'sumber link'.
    Expected: the boilerplate is removed."""
    assert removed not in malay.remove_source_style(raw)


def test_malay_remove_source_style_keeps_content_and_cited_names():
    """Normal Malay sentences, one citing 'polis gosip' (Gossip Cop). Expected: unchanged."""
    for text in ["Kerajaan akan menaikkan harga minyak pada Isnin", "laporan polis gosip mengatakan cerita itu palsu"]:
        assert malay.remove_source_style(text) == text


def test_malay_clean_preprocessing_differs_only_by_the_removal():
    """preprocess_clean vs preprocess. Expected: same output when there is no boilerplate; boilerplate words
    only removed by preprocess_clean (the original preprocess() is unchanged)."""
    plain = "Kerajaan menaikkan harga minyak"
    assert malay.preprocess_clean(plain, use_stemming=False) == malay.preprocess(plain, use_stemming=False)
    noisy = plain + " sumber link"
    assert "link" in malay.preprocess(noisy, use_stemming=False).split()
    assert "link" not in malay.preprocess_clean(noisy, use_stemming=False).split()
