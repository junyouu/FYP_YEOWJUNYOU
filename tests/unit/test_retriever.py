"""Unit tests: multi-source retriever and cache (src/retrieval/retriever.py, cache.py)."""
import time

from src.retrieval.base import Evidence
from src.retrieval.cache import JsonCache
from src.retrieval.retriever import EvidenceRetriever, deduplicate


def test_merges_sources_and_records_status(static_source, make_evidence):
    """Two sources returning 1 and 2 items. Expected: 3 merged items, status 'ok (n)' per source, keyword query."""
    a = static_source("a", [make_evidence("A1", url="https://a/1")])
    b = static_source("b", [make_evidence("B1", url="https://b/1"), make_evidence("B2", url="https://b/2")])
    res = EvidenceRetriever([a, b], use_cache=False).retrieve("Malaysia raises the fuel prices", "en")
    assert sorted(e.title for e in res.evidence) == ["A1", "B1", "B2"]
    assert res.source_status == {"a": "ok (1)", "b": "ok (2)"}
    assert res.query == "Malaysia raises fuel prices"


def test_failing_source_does_not_break_retrieval(static_source, make_evidence):
    """One source raises ConnectionError. Expected: the other source's evidence is returned; the failure is recorded."""
    good = static_source("good", [make_evidence("ok")])
    bad = static_source("bad", error=ConnectionError("down"))
    res = EvidenceRetriever([good, bad], use_cache=False).retrieve("claim words here", "en")
    assert [e.title for e in res.evidence] == ["ok"]
    assert res.source_status["bad"] == "error: ConnectionError"


def test_slow_source_times_out(static_source, make_evidence):
    """A source that takes 3 s with a 0.5 s limit. Expected: answer within 2.5 s, slow source marked 'error: timeout'."""
    fast = static_source("fast", [make_evidence("fast")])
    slow = static_source("slow", [make_evidence("slow", url="https://slow")], delay=3)
    t = time.time()
    res = EvidenceRetriever([fast, slow], use_cache=False, timeout_s=0.5).retrieve("claim words here", "en")
    assert time.time() - t < 2.5
    assert res.source_status["slow"] == "error: timeout"
    assert [e.title for e in res.evidence] == ["fast"]


def test_language_and_disabled_sources_are_skipped(static_source):
    """A Malay-only source for an English claim and a disabled source. Expected: both 'skipped' and never called."""
    ms_only = static_source("ms_only", languages=("ms",))
    off = static_source("off", enabled=False)
    res = EvidenceRetriever([ms_only, off], use_cache=False).retrieve("claim words here", "en")
    assert res.source_status == {"ms_only": "skipped", "off": "skipped"}
    assert ms_only.calls == [] and off.calls == []


def test_falls_back_to_shorter_query_when_no_results(static_source, make_evidence):
    """A source that only answers short queries. Expected: a second, 3-term query is tried and its result returned."""
    class PickySource(static_source):
        def search(self, query, lang, max_results=5):
            self.calls.append((query, lang))
            return [make_evidence("hit")] if len(query.split()) <= 3 else []
    src = PickySource("picky")
    res = EvidenceRetriever([src], use_cache=False).retrieve(
        "Kerajaan Malaysia akan menaikkan harga minyak RON95 mulai esok", "ms")
    assert len(src.calls) == 2 and len(src.calls[1][0].split()) == 3
    assert [e.title for e in res.evidence] == ["hit"]


def test_cache_avoids_second_call(static_source, make_evidence, tmp_path):
    """Same query twice with a cache. Expected: the source is called once; second result marked 'cached'."""
    src = static_source("s", [make_evidence("cached item")])
    r = EvidenceRetriever([src], cache=JsonCache(tmp_path / "c.json"))
    first = r.retrieve("claim words here", "en")
    second = r.retrieve("claim words here", "en")
    assert len(src.calls) == 1
    assert second.source_status["s"] == "cached (1)"
    assert [e.title for e in second.evidence] == [e.title for e in first.evidence]


def test_cache_persists_and_expires(tmp_path):
    """Cache written to disk and reloaded. Expected: value survives reload; expired entries and missing files return None."""
    path = tmp_path / "c.json"
    JsonCache(path).set("k", [1, 2])
    assert JsonCache(path).get("k") == [1, 2]                 # reloaded from disk
    assert JsonCache(path, ttl_hours=0).get("k") is None      # expired
    assert JsonCache(tmp_path / "missing.json").get("k") is None


def test_deduplicate_by_url_and_title():
    """Items with repeated URL or title. Expected: duplicates removed, first occurrence kept."""
    items = [Evidence("a", "Same Title", "", "https://x/1"), Evidence("b", "same  title", "", "https://x/2"),
             Evidence("c", "Other", "", "https://x/1"), Evidence("d", "New", "", "https://x/3")]
    assert [e.source for e in deduplicate(items)] == ["a", "d"]


def test_evidence_text_combines_title_and_snippet():
    """Evidence text. Expected: 'title. snippet'; for fact-check posts whose title is the rumour, only the snippet."""
    assert Evidence("s", "Title", "Body text.", "u").text() == "Title. Body text."
    assert Evidence("s", "Title", "", "u").text() == "Title"
    assert Evidence("s", "Rumour", "Official answer.", "u", title_is_claim=True).text() == "Official answer."


# ---------------------------------------------------------------- retrieval v2 (Malay evidence)
def test_v2_searches_fact_check_sources_with_both_queries(static_source, make_evidence):
    """v2 strategy with a fact-check source and a news source, both returning results. Expected: the fact-check
    source is searched with the full AND the short query; the news source only once."""
    fc = static_source("sebenarnya", [make_evidence("fc", url="https://sebenarnya.my/1", lang="ms")], languages=("ms",))
    news = static_source("google_news", [make_evidence("news", url="https://x.my/1", lang="ms")], languages=("ms",))
    claim = "Kerajaan Malaysia didakwa memberikan bantuan tunai RM1000 kepada setiap rakyat melalui WhatsApp"
    res = EvidenceRetriever([fc, news], use_cache=False, strategy="v2", cross_lingual=False).retrieve(claim, "ms")
    assert len(fc.calls) == 2 and len(fc.calls[1][0].split()) == 3
    assert len(news.calls) == 1
    assert {e.title for e in res.evidence} == {"fc", "news"}


def test_v1_strategy_is_the_original_behaviour(static_source, make_evidence):
    """A fact-check source with the default strategy. Expected: searched once (no extra short query)."""
    fc = static_source("sebenarnya", [make_evidence("fc", lang="ms")], languages=("ms",))
    EvidenceRetriever([fc], use_cache=False).retrieve("Kerajaan Malaysia memberikan bantuan tunai kepada semua rakyat", "ms")
    assert len(fc.calls) == 1


def test_unknown_strategy_rejected():
    """Unknown strategy name. Expected: ValueError."""
    import pytest
    with pytest.raises(ValueError):
        EvidenceRetriever([], use_cache=False, strategy="v9")


# ---------------------------------------------------------------- retrieval v2: cross-lingual search
from src.retrieval.translate import ClaimTranslator  # noqa: E402


def _stub_translator(calls):
    def fn(texts, src, tgt):
        calls.append((tuple(texts), src, tgt))
        return ["The government will give RM1000 cash aid to every citizen via WhatsApp"] * len(texts)
    return ClaimTranslator(translate_fn=fn, use_cache=False)


def test_v2_also_searches_english_sources_with_the_translated_malay_claim(static_source, make_evidence):
    """v2, Malay claim; one source supports en+ms, one only ms; stub translator. Expected: the claim is translated
    ms->en once, the bilingual source is searched in Malay AND in English (status '<name> (en)'), the Malay-only
    source only in Malay, and the English evidence is merged in."""
    calls = []
    both = static_source("google_news", [make_evidence("ms item", url="https://x.my/1", lang="ms"),
                                         make_evidence("en item", url="https://x.com/2", lang="en")])
    ms_only = static_source("sebenarnya", [make_evidence("fc", url="https://sebenarnya.my/1", lang="ms")], languages=("ms",))
    r = EvidenceRetriever([both, ms_only], use_cache=False, strategy="v2", translator=_stub_translator(calls))
    res = r.retrieve("Kerajaan Malaysia didakwa memberikan bantuan tunai RM1000 kepada setiap rakyat melalui WhatsApp", "ms")
    assert calls and calls[0][1:] == ("ms", "en")
    assert res.translated_claim.startswith("The government") and "WhatsApp" in res.query_en
    assert {lang for _, lang in both.calls} == {"ms", "en"} and {lang for _, lang in ms_only.calls} == {"ms"}
    assert "google_news (en)" in res.source_status
    assert {"ms item", "en item", "fc"} <= {e.title for e in res.evidence}


def test_no_translation_for_english_claims_or_v1(static_source, make_evidence):
    """English claim with v2, and a Malay claim with v1. Expected: the translator is never called."""
    calls = []
    src = static_source("google_news", [make_evidence("x")])
    EvidenceRetriever([src], use_cache=False, strategy="v2", translator=_stub_translator(calls)).retrieve(
        "The government will give cash aid to every citizen", "en")
    EvidenceRetriever([src], use_cache=False, strategy="v1", translator=_stub_translator(calls)).retrieve(
        "Kerajaan akan memberi bantuan tunai kepada semua rakyat", "ms")
    assert calls == []


def test_failed_translation_does_not_break_retrieval(static_source, make_evidence):
    """A translator that raises. Expected: Malay retrieval still returns the Malay evidence, no English search."""
    def boom(texts, src, tgt):
        raise RuntimeError("model missing")
    src = static_source("google_news", [make_evidence("ms item", lang="ms")])
    res = EvidenceRetriever([src], use_cache=False, strategy="v2",
                            translator=ClaimTranslator(translate_fn=boom, use_cache=False)).retrieve(
        "Kerajaan akan memberi bantuan tunai kepada semua rakyat", "ms")
    assert [e.title for e in res.evidence] == ["ms item"] and res.translated_claim == ""
    assert "google_news (en)" not in res.source_status


def test_translator_caches_translations(tmp_path):
    """The same claim translated twice with a disk cache. Expected: the model is called once."""
    from src.retrieval.cache import JsonCache
    calls = []
    t = ClaimTranslator(translate_fn=lambda texts, s, g: calls.append(texts) or ["hello"],
                        cache=JsonCache(tmp_path / "t.json"))
    assert t.translate("helo", "ms", "en") == t.translate("helo", "ms", "en") == "hello"
    assert len(calls) == 1
