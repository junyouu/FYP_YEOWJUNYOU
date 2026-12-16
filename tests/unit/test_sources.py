"""Unit tests: evidence sources (src/retrieval/sources.py) with canned API responses (no network)."""
import pytest

from src.retrieval.sources import (GoogleFactCheckSource, GoogleNewsSource, SebenarnyaSource, WikipediaSource,
                                   rating_sentence, strip_html)

WIKI = {"query": {"pages": [
    {"index": 2, "title": "Paris", "extract": "Paris is the capital of France.", "fullurl": "https://en.wikipedia.org/wiki/Paris"},
    {"index": 1, "title": "Eiffel Tower", "extract": "The Eiffel Tower is in Paris.", "fullurl": "https://en.wikipedia.org/wiki/Eiffel_Tower"},
    {"index": 3, "title": "Empty page", "extract": "", "fullurl": "https://en.wikipedia.org/wiki/Empty"},
]}}

RSS = b"""<?xml version="1.0" encoding="UTF-8"?><rss><channel>
<item><title>RON95 price stays at RM2.05 - The Star</title><link>https://news.google.com/rss/articles/abc</link>
<pubDate>Mon, 01 Sep 2025 10:00:00 GMT</pubDate><source url="https://www.thestar.com.my">The Star</source></item>
<item><title>Subsidy rationalisation explained - Bernama</title><link>https://news.google.com/rss/articles/def</link>
<pubDate>Tue, 02 Sep 2025 10:00:00 GMT</pubDate><source url="https://www.bernama.com">Bernama</source></item>
</channel></rss>"""

WP = [{"title": {"rendered": "Harga RON95 Naik Esok &#8211; Palsu"}, "link": "https://sebenarnya.my/ron95",
       "date": "2025-09-01T10:00:00", "excerpt": {"rendered": "<p>Menurut MOF: harga RON95 kekal RM2.05. [&hellip;]</p>"}},
      {"title": {"rendered": "Tiada petikan"}, "link": "https://sebenarnya.my/x", "date": "", "excerpt": {"rendered": ""}}]

FACTCHECK = {"claims": [{"text": "5G spreads COVID-19", "claimReview": [
    {"publisher": {"site": "factcheck.afp.com"}, "url": "https://factcheck.afp.com/5g", "title": "No, 5G does not spread COVID",
     "textualRating": "False", "reviewDate": "2020-04-01"}]}]}


def test_wikipedia_parses_pages_in_search_order_and_skips_empty(fake_http):
    """Canned Wikipedia API answer. Expected: pages in search order, empty page skipped, correct API URL and query."""
    http = fake_http({"wikipedia.org": WIKI})
    items = WikipediaSource(http).search("Eiffel Tower", "en", 5)
    assert [e.title for e in items] == ["Eiffel Tower", "Paris"]
    assert items[0].domain == "wikipedia.org" and items[0].lang == "en"
    url, params = http.requests[0]
    assert url == "https://en.wikipedia.org/w/api.php" and params["gsrsearch"] == "Eiffel Tower"


def test_wikipedia_uses_malay_wikipedia_for_malay(fake_http):
    """Malay query. Expected: ms.wikipedia.org is queried."""
    http = fake_http({"wikipedia.org": {"query": {"pages": []}}})
    WikipediaSource(http).search("harga minyak", "ms", 3)
    assert http.requests[0][0] == "https://ms.wikipedia.org/w/api.php"


def test_google_news_strips_publisher_and_uses_publisher_domain(fake_http):
    """Canned Google News RSS. Expected: ' - Publisher' removed from titles, publisher's own domain used, Malaysian Malay edition."""
    http = fake_http({"news.google.com": RSS})
    items = GoogleNewsSource(http).search("RON95", "ms", 5)
    assert [e.title for e in items] == ["RON95 price stays at RM2.05", "Subsidy rationalisation explained"]
    assert [e.domain for e in items] == ["thestar.com.my", "bernama.com"]
    assert http.requests[0][1]["ceid"] == "MY:ms"


def test_google_news_respects_max_results(fake_http):
    """max_results = 1. Expected: one item."""
    assert len(GoogleNewsSource(fake_http({"news.google.com": RSS})).search("x", "en", 1)) == 1


def test_sebenarnya_uses_excerpt_not_title_as_evidence(fake_http):
    """Canned sebenarnya.my posts. Expected: post without excerpt dropped; the excerpt (official answer) is the evidence, not the rumour in the title; English not supported."""
    items = SebenarnyaSource(fake_http({"sebenarnya.my": WP})).search("RON95", "ms", 5)
    assert len(items) == 1                                    # post without excerpt dropped
    e = items[0]
    assert e.title == "Harga RON95 Naik Esok – Palsu"
    assert e.snippet == "Menurut MOF: harga RON95 kekal RM2.05."
    assert e.title_is_claim and e.text() == e.snippet         # the rumour in the title is not evidence
    assert not SebenarnyaSource(fake_http({})).supports("en")


def test_factcheck_disabled_without_key_and_parses_reviews_with_key(fake_http):
    """Fact Check API without and with a key. Expected: disabled without a key; with a key, the review becomes 'It is false that ...' from factcheck.afp.com."""
    assert not GoogleFactCheckSource(fake_http({}), api_key="").supports("en")
    src = GoogleFactCheckSource(fake_http({"factchecktools": FACTCHECK}), api_key="k")
    [e] = src.search("5G COVID", "en", 5)
    assert e.domain == "factcheck.afp.com" and e.rating == "False"
    assert e.text() == "It is false that 5G spreads COVID-19"


@pytest.mark.parametrize("rating, lang, expected", [
    ("Mostly False", "en", "It is false that X"), ("Pants on Fire!", "en", "It is false that X"),
    ("True", "en", "It is true that X"), ("Palsu", "ms", "Tidak benar bahawa X"),
    ("Needs context", "en", "Fact-checkers rated the claim 'X' as: Needs context")])
def test_rating_sentence(rating, lang, expected):
    """Fact-check ratings in EN and MS. Expected: false/true ratings turned into a sentence NLI can use; other ratings quoted."""
    assert rating_sentence("X", rating, lang) == expected


def test_strip_html():
    """HTML with entities. Expected: plain text 'Hello dunia & semua'."""
    assert strip_html("<p>Hello&nbsp;<b>dunia</b> &amp; semua</p>") == "Hello dunia & semua"


def test_empty_query_makes_no_request(fake_http):
    """Empty query to every source. Expected: no HTTP request, empty results."""
    http = fake_http({})
    for src in (WikipediaSource(http), GoogleNewsSource(http), SebenarnyaSource(http)):
        assert src.search("", "ms", 5) == []
    assert http.requests == []


# ---------------------------------------------------------------- retrieval v2: Fact Check in any language
def test_factcheck_v2_searches_malay_claims_in_every_language(fake_http):
    """Malay claim with any_language_for=('ms',). Expected: no languageCode sent, and an English review keeps its
    own language and an English rating sentence; English claims still use the language filter."""
    http = fake_http({"factchecktools": {"claims": [{"text": "Vaccines contain chips", "claimReview": [
        {"publisher": {"site": "factcheck.afp.com"}, "url": "https://factcheck.afp.com/x", "title": "No chips",
         "textualRating": "False", "languageCode": "en"}]}]}})
    src = GoogleFactCheckSource(http, api_key="k", any_language_for=("ms",))
    [e] = src.search("vaksin cip", "ms", 5)
    assert "languageCode" not in http.requests[-1][1]
    assert e.lang == "en" and e.text() == "It is false that Vaccines contain chips"
    src.search("vaccine chips", "en", 5)
    assert http.requests[-1][1]["languageCode"] == "en"


def test_default_sources_are_the_same_for_both_versions():
    """default_sources for v1 and v2. Expected: the same four sources with the language filter on (the tried
    all-language Fact Check search is not used; v2 translates Malay claims instead)."""
    from src.retrieval.sources import default_sources
    v1, v2 = default_sources(version="v1"), default_sources(version="v2")
    assert [s.name for s in v1] == [s.name for s in v2] == ["wikipedia", "google_news", "sebenarnya", "google_factcheck"]
    assert all(getattr(s, "any_language_for", ()) == () for s in v1 + v2)
    assert not v1[-1].careful_ratings and v2[-1].careful_ratings


def test_v2_fact_check_sentence_follows_the_rating_direction(fake_http):
    """A Malay ClaimReview rated 'Tak Benar' (not true). Expected: v1 keeps its original sentence ('Adalah benar
    bahawa ...'); v2 (careful_ratings) says 'Tidak benar bahawa ...'."""
    review = {"claims": [{"text": "Vaksin mengandungi cip", "claimReview": [
        {"publisher": {"site": "sebenarnya.my"}, "url": "https://x/1", "title": "t", "textualRating": "Tak Benar"}]}]}
    v1 = GoogleFactCheckSource(fake_http({"factchecktools": review}), api_key="k").search("vaksin cip", "ms", 5)
    v2 = GoogleFactCheckSource(fake_http({"factchecktools": review}), api_key="k", careful_ratings=True).search("vaksin cip", "ms", 5)
    assert v1[0].snippet == "Adalah benar bahawa Vaksin mengandungi cip"
    assert v2[0].snippet == "Tidak benar bahawa Vaksin mengandungi cip"


# ---------------------------------------------------------------- NLI v2: reading ClaimReview ratings
from src.retrieval.sources import rating_sign  # noqa: E402


@pytest.mark.parametrize("rating, sign", [
    ("False", -1), ("Pants on Fire!", -1), ("Misleading", -1), ("Palsu", -1),
    ("Tak Benar", -1), ("This is not true. It is an old rumour.", -1), ("No evidence of this", -1),
    ("True", 1), ("Benar", 1), ("Mostly True", 1),
    ("Partly true", 0), ("Mixture", 0), ("Needs context", 0), ("Satire", 0), ("", 0)])
def test_rating_sign_reads_negations_and_mixed_ratings(rating, sign):
    """ClaimReview ratings in English and Malay, incl. negated and mixed ones. Expected: -1 false, +1 true,
    0 mixed or unclear ('Tak Benar' = 'not true' is false, although it contains 'benar' = 'true')."""
    assert rating_sign(rating) == sign


def test_v1_rating_sentence_keeps_its_original_behaviour():
    """The v1 sentence for 'Tak Benar'. Expected: unchanged ('Adalah benar bahawa X'); this known v1 error is why
    NLI v2 reads the rating with rating_sign() instead (documented in the v2 improvements report)."""
    assert rating_sentence("X", "Tak Benar", "ms") == "Adalah benar bahawa X"
    assert rating_sign("Tak Benar") == -1


def test_factcheck_source_keeps_the_reviewed_claim(fake_http):
    """A ClaimReview result. Expected: the fact-checked claim text is stored on the evidence for NLI v2."""
    src = GoogleFactCheckSource(fake_http({"factchecktools": FACTCHECK}), api_key="k")
    [e] = src.search("5G COVID", "en", 5)
    assert e.claim_reviewed == "5G spreads COVID-19"
