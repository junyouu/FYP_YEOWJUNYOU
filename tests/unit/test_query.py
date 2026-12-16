"""Unit tests: query building for evidence retrieval (src/retrieval/query.py)."""
from src.retrieval.query import build_query, keywords


def test_english_function_words_removed():
    """English claim. Expected: function words removed -> ['vaccine', 'safe', 'children']."""
    assert keywords("The vaccine is not safe for the children", "en") == ["vaccine", "safe", "children"]


def test_malay_function_words_removed():
    """Malay claim. Expected: 'akan', 'di' removed; content words kept."""
    assert keywords("Kerajaan akan menaikkan harga minyak di Malaysia", "ms") == \
        ["Kerajaan", "menaikkan", "harga", "minyak", "Malaysia"]


def test_duplicates_and_short_tokens_removed_numbers_kept():
    """Duplicates, a 2-letter word and numbers. Expected: ['Covid', '19', 'deaths', '2021']."""
    assert keywords("Covid covid 19 deaths in 2021 up", "en") == ["Covid", "19", "deaths", "2021"]


def test_long_claim_keeps_names_and_numbers_first_in_claim_order():
    """Long claim, 4-term limit. Expected: names and numbers kept first, in claim order."""
    q = build_query("Bill Gates is secretly putting tracking microchips inside every COVID-19 vaccine dose "
                    "distributed worldwide", "en", max_terms=4)
    assert q.split() == ["Bill", "Gates", "COVID-19", "distributed"]


def test_short_claim_unchanged():
    """Two-word Malay claim. Expected: unchanged."""
    assert build_query("Najib dibebaskan", "ms") == "Najib dibebaskan"


def test_empty_claim():
    """Empty and stopword-only claims. Expected: empty query."""
    assert build_query("", "en") == ""
    assert build_query("the is of", "en") == ""


# ---------------------------------------------------------------- retrieval v2 queries
import pytest  # noqa: E402

from src.retrieval.query import frequency_rank  # noqa: E402

HOAX = "Mesej itu mendakwa pihak berkuasa mengetahui bahaya tersebut tetapi merahsiakannya daripada orang ramai"


def test_v1_query_is_unchanged_by_default():
    """Default version. Expected: identical to version='v1' (the original method is kept)."""
    assert build_query(HOAX, "ms") == build_query(HOAX, "ms", version="v1")


def test_v2_drops_attribution_words():
    """Malay hoax sentence framed as 'the message claims ...'. Expected: v1 keeps 'Mesej'/'mendakwa' in the
    query; v2 leaves them out."""
    assert {"Mesej", "mendakwa"} <= set(build_query(HOAX, "ms").split())
    assert not {"Mesej", "mendakwa"} & set(build_query(HOAX, "ms", version="v2").split())


def test_v2_prefers_rare_words_over_long_common_words():
    """Long claim with common long words ('menerima') and specific ones ('bank'). Expected: v2 keeps the rarer
    words, ranked by the lexicon frequency."""
    if not frequency_rank("ms"):
        pytest.skip("lexicon not built")
    claim = ("Menurut mesej tersebut, pemohon hanya perlu mengisi nombor kad pengenalan dan maklumat akaun bank "
             "untuk menerima wang dalam masa 24 jam")
    v1, v2 = build_query(claim, "ms").split(), build_query(claim, "ms", version="v2").split()
    assert "menerima" in v1 and "menerima" not in v2
    assert "bank" in v2 and "bank" not in v1


def test_v2_sentence_initial_word_is_not_treated_as_a_name():
    """Claim starting with a capitalised common word ('Kajian'), 3-term query. Expected: the number is kept and
    'Kajian' is not ranked as a name."""
    claim = "Kajian melibatkan kira-kira 500 pesakit mendapati ubat ivermectin memulihkan mereka dengan cepat"
    q = build_query(claim, "ms", max_terms=3, version="v2").split()
    assert "500" in q and "Kajian" not in q
    assert "Kajian" in build_query(claim, "ms", max_terms=3).split()          # v1 treats it as a name


def test_unknown_query_version_rejected():
    """Unknown version name. Expected: ValueError."""
    with pytest.raises(ValueError):
        build_query("claim", "en", version="v9")
