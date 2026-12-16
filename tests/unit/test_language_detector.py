"""Unit tests: language detection (src/language/detector.py).

Short texts test the core rules, which the article detector also applies to every 20-word window.
Article-length texts test the three additions: script check, window voting and the Malay-relatives check.
"""
import pytest

from src.language.detector import (detect_langdetect_only, detect_language, detect_language_original,
                                   exclusive_lexicons, function_word_counts, latin_share, malay_relative_signals)

EN_ARTICLE = ("The Health Ministry said on Friday that the national vaccination programme will be extended to "
              "children aged five to eleven from next month. Parents can register through the official appointment "
              "system, and vaccination centres will open in every state. The minister said the decision followed a "
              "review of clinical trial data and advice from the expert committee.")
MS_ARTICLE = ("Kementerian Kesihatan berkata pada Jumaat bahawa program vaksinasi kebangsaan akan dilanjutkan kepada "
              "kanak-kanak berumur lima hingga sebelas tahun mulai bulan depan. Ibu bapa boleh mendaftar melalui "
              "sistem temu janji rasmi, dan pusat vaksinasi akan dibuka di setiap negeri. Menteri berkata keputusan "
              "itu dibuat selepas semakan data ujian klinikal dan nasihat jawatankuasa pakar.")
ID_ARTICLE = ("Kementerian Kesehatan mengatakan pada hari Jumat bahwa program vaksinasi nasional akan diperluas untuk "
              "anak-anak berusia lima hingga sebelas tahun mulai bulan depan karena kasus terus meningkat. Orang tua "
              "bisa mendaftar melalui sistem resmi, dan pemerintah provinsi akan membuka pusat vaksinasi di setiap "
              "kabupaten. Biaya vaksinasi ditanggung pemerintah dan tidak dipungut uang sepeser pun.")
JV_ARTICLE = ("Kementerian Kesehatan ngendika ing dina Jemuwah yen program vaksinasi nasional bakal dilanjutake kanggo "
              "bocah-bocah umur lima nganti sewelas taun wiwit sasi ngarep. Wong tuwa bisa ndhaftar liwat sistem resmi, "
              "lan pusat vaksinasi bakal dibukak ing saben provinsi. Menteri ngendika keputusan kasebut digawe sawise "
              "mriksa data uji klinis lan pitutur saka panitia ahli.")
ZH_WITH_ENGLISH = ("在电子计算机领域中，灰阶（Gray scale）数字影像是每个像素只有一个采样颜色的影像。这类影像通常显示为从最暗黑色到"
                   "最亮的白色的灰度，尽管理论上这个采样可以是任何颜色的不同深浅。")


# ------------------------------------------------------------------ core rules (short text / one window)
@pytest.mark.parametrize("text", [
    "The government announced a new budget for the health ministry on Friday.",
    "Scientists say the vaccine is safe and effective for children.",
    "Vaccines cause autism",                     # no function words: vocabulary vote
    "5G towers spread covid",
    "Trump wins election",
])
def test_english_short_texts(text):
    """Short English texts, including some with no function words.
    Expected: 'en' (core rules, also used for each 20-word window of an article)."""
    assert detect_language(text).lang == "en"


@pytest.mark.parametrize("text", [
    "Kerajaan akan menaikkan harga minyak RON95 mulai esok.",
    "Menteri Kesihatan berkata vaksin itu selamat untuk kanak-kanak.",
    "Harga telur naik",                          # no function words: vocabulary vote
    "PM Anwar umum cuti umum",
    "Gempa bumi Sabah",
])
def test_malay_short_texts(text):
    """Short Malay texts, including some with no function words. Expected: 'ms'."""
    assert detect_language(text).lang == "ms"


@pytest.mark.parametrize("text", [
    "新冠疫苗含有芯片",
    "வணக்கம் உலகம்",
    "Le gouvernement a annoncé un nouveau budget pour la santé publique aujourd'hui",
    "El presidente anunció nuevas medidas económicas para el país",
])
def test_other_languages(text):
    """Chinese, Tamil, French and Spanish. Expected: 'other' (no classifier for these languages)."""
    assert detect_language(text).lang == "other"


@pytest.mark.parametrize("text", ["", "   ", "12345 !!!", None])
def test_empty_or_unusable_input(text):
    """Empty, whitespace, digits/punctuation only, None. Expected: 'other' with confidence 0 (no crash)."""
    r = detect_language(text)
    assert r.lang == "other" and r.confidence == 0.0


def test_langdetect_reports_malay_as_indonesian_which_is_mapped():
    """langdetect alone on an Indonesian sentence (it has no Malay profile).
    Expected: its 'id' answer is mapped to 'ms' - which is why the Malay-relatives check is needed."""
    r = detect_langdetect_only("Pemerintah Indonesia mengumumkan anggaran baru untuk kementerian kesehatan.")
    assert r.lang == "ms" and "id" in r.raw["langdetect"]


def test_function_word_counts():
    """Function-word counter. Expected: (EN hits, MS hits, words) = (4, 0, 6) and (0, 4, 7)."""
    assert function_word_counts("The cat is on the mat") == (4, 0, 6)
    assert function_word_counts("Kucing itu di atas tikar yang baru") == (0, 4, 7)


def test_lexicons_are_loaded_and_disjoint():
    """Exclusive EN/MS vocabularies built from the training splits.
    Expected: both larger than 10,000 words and no word in both."""
    en_only, ms_only = exclusive_lexicons()
    assert len(en_only) > 10_000 and len(ms_only) > 10_000
    assert not en_only & ms_only


def test_result_reports_method_and_signals():
    """'Vaccines cause autism'. Expected: decided by word votes (3 English-only words, 0 Malay-only), confidence in [0, 1]."""
    r = detect_language("Vaccines cause autism")
    assert r.method == "word_votes"
    assert r.raw["en_lexicon_words"] == 3 and r.raw["ms_lexicon_words"] == 0
    assert 0 <= r.confidence <= 1


def test_detection_is_deterministic():
    """Same text five times. Expected: the same answer every time (langdetect is seeded)."""
    assert {detect_language("Najib dibebaskan").lang for _ in range(5)} == {"ms"}


# ------------------------------------------------------------------ article additions
def test_english_and_malay_articles():
    """Full English and Malay articles (~60 words). Expected: 'en' and 'ms', decided by window voting."""
    en, ms = detect_language(EN_ARTICLE), detect_language(MS_ARTICLE)
    assert (en.lang, ms.lang) == ("en", "ms")
    assert en.method.startswith("window_vote") and ms.method.startswith("window_vote")


def test_mixed_article_goes_to_its_main_language():
    """English article (60 words) with a Malay quote (about a third of the words), and the reverse.
    Expected: each goes to the language covering most words."""
    en_mixed = EN_ARTICLE + " " + " ".join(MS_ARTICLE.split()[:25])
    ms_mixed = MS_ARTICLE + " " + " ".join(EN_ARTICLE.split()[:25])
    assert detect_language(en_mixed).lang == "en"
    assert detect_language(ms_mixed).lang == "ms"


def test_non_latin_script_with_english_terms_is_other():
    """Chinese text containing an English term in brackets.
    Expected: 'other' via the script check (the original detector let the English words decide)."""
    r = detect_language(ZH_WITH_ENGLISH)
    assert r.lang == "other" and r.method == "non_latin_script"
    assert latin_share(ZH_WITH_ENGLISH) < 0.5


def test_indonesian_article_is_not_treated_as_malay():
    """Indonesian article using 'bahwa', 'karena', 'bisa', 'pemerintah', 'uang', 'kabupaten'.
    Expected: 'other' (Indonesian spelling); the original detector sent it to the Malay model."""
    r = detect_language(ID_ARTICLE)
    assert r.lang == "other" and r.method.endswith("indonesian_spelling")
    assert detect_language_original(ID_ARTICLE).lang == "ms"


def test_javanese_article_is_not_treated_as_malay():
    """Javanese article. Expected: 'other' because too few of its words are in the Malay vocabulary."""
    r = detect_language(JV_ARTICLE)
    assert r.lang == "other" and r.method.endswith("low_malay_coverage")


def test_malay_article_passes_the_relatives_check():
    """Malay article using 'bahawa', 'boleh', 'selepas'.
    Expected: more Malay-only than Indonesian-only words and high Malay vocabulary coverage, so it stays 'ms'."""
    sig = malay_relative_signals(MS_ARTICLE)
    assert sig["malay_only_words"] > sig["indonesian_only_words"]
    assert sig["malay_vocabulary_coverage"] > 0.8


def test_single_indonesian_word_does_not_reject_malay():
    """Malay article containing one Indonesian-looking word ('karena').
    Expected: still 'ms' - at least two Indonesian-only words are needed."""
    assert detect_language(MS_ARTICLE.replace("bahawa", "karena")).lang == "ms"


def test_switches_reproduce_the_original_detector():
    """All three additions switched off. Expected: identical to detect_language_original()."""
    for text in (EN_ARTICLE, ID_ARTICLE, ZH_WITH_ENGLISH):
        a = detect_language(text, script_check=False, windows=False, malay_relatives_check=False)
        assert a.lang == detect_language_original(text).lang
