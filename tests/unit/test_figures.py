"""Unit tests: figure check (src/nli/figures.py) and the Malay search for English claims (retriever both_ways),
of the final system (2026-12-13; figure check V2 2026-12-14)."""
from src.config import SYSTEM_VERSION, SYSTEM_VERSIONS
from src.matching.semantic import SemanticMatcher
from src.nli.figures import check, classify, compare, figures, mask, numbers, unglue
from src.retrieval.fulltext import Page, extract
from src.retrieval.retriever import EvidenceRetriever

ORIGINAL = ("Over 65% of US imports from Malaysia in the first nine months of 2026 matched the proposed tariff "
            "exemption list, up from 49.7% a year earlier.")
ALTERED = ("Over 30% of US imports from Malaysia in the first nine months of 1900 matched the proposed tariff "
           "exemption list, up from 10% a year earlier.")


def page(*sentences, cred=0.85):
    return (list(sentences), "theedgemalaysia.com", "https://theedgemalaysia.com/node/1", cred)


def encode(stub_encoder):
    return SemanticMatcher(encoder=stub_encoder).encode


def test_numbers_and_mask():
    """Percentages, years, decimals and thousands separators. Expected: numeric values in order; mask -> '#'."""
    assert numbers(ORIGINAL) == [65.0, 2026.0, 49.7]
    assert numbers("RM1,200 for 3 people.") == [1200.0, 3.0]
    assert mask("Over 65% in 2026.") == "Over #% in #."
    assert mask("RM1.2 billion and 5 juta.") == "RM# and #."


def test_scale_words_give_the_same_value():
    """'1.2 million', 'RM1.2mil', '1.2 juta' and '1,200,000'. Expected: all 1,200,000; 'bilik' is not a scale word."""
    for t in ("1.2 million people", "RM1.2mil", "1.2 juta orang", "1,200,000 people"):
        assert numbers(t) == [1_200_000.0], t
    assert numbers("3 bilik") == [3.0]


def test_years_and_dates_are_marked():
    """Years (1800-2100, four digits) and dates (Nov 30, 30 November, 30 Disember, 30/11/2026) are dates; a
    percentage, money or a five-digit number is not. Expected: the is_date flags below."""
    flags = lambda t: [f.is_date for f in figures(t)]
    assert flags("On Nov 30, 2026, 12 people") == [True, True, False]
    assert flags("pada 30 Disember 2026 seramai 12 orang") == [True, True, False]
    assert flags("on 30/11/2026") == [True, True, True]
    assert flags("RM2000 and 2000% and 20000") == [False, False, False]
    assert flags("and may 3 people") == [False]


def test_tolerance_years_and_dates_in_the_comparison():
    """Expected: rounding within 5% is the same figure (49.7 vs 50) but 20% is not; a changed year is ignored when both
    sentences have other figures; a sentence whose only figure is a year is compared on it, exactly."""
    f = figures
    assert classify(f("up 49.7% to RM1.2 billion"), f("up 50% to RM1,200,000,000")) == "match"
    assert classify(f("up 40% in 2026"), f("up 50% in 2026")) == "conflict"
    assert classify(f("up 50% in 2025"), f("up 50% in 2026")) == "match"
    assert classify(f("the law was passed in 2019"), f("the law was passed in 2018")) == "conflict"
    assert classify(f("the law was passed in 2019"), f("the law, passed in 2019, covers 300 firms")) == "match"


def test_changed_figures_are_a_conflict(stub_encoder):
    """The article's sentence with its numbers changed; the source page has the original sentence.
    Expected: one conflict listing both sets of numbers."""
    found = compare(["Intro sentence without numbers.", ALTERED], [page("Some other line.", ORIGINAL)],
                    encode(stub_encoder))
    assert [f.kind for f in found] == ["conflict"]
    # the years (1900 vs 2026) are left out: both sentences have other figures
    assert found[0].article_numbers == ["30", "10"] and found[0].source_numbers == ["65", "49.7"]


def test_same_figures_are_a_match(stub_encoder):
    """The article's sentence is on the page unchanged. Expected: a match, no conflict."""
    found = compare([ORIGINAL], [page(ORIGINAL)], encode(stub_encoder))
    assert [f.kind for f in found] == ["match"]


def test_different_statement_with_other_numbers_is_ignored(stub_encoder):
    """A page sentence about something else (other words) with other numbers. Expected: no finding."""
    other = "Memory modules accounted for 94.3% of the net increase in exports in 2026."
    assert compare([ALTERED], [page(other)], encode(stub_encoder)) == []


def test_article_with_fewer_numbers_is_not_a_conflict(stub_encoder):
    """The page sentence adds a figure the article leaves out (every article number is on the page).
    Expected: a match, not a conflict."""
    art = "Over 65% of US imports from Malaysia matched the proposed tariff exemption list."
    src = "Over 65% of US imports from Malaysia matched the proposed tariff exemption list in 2026."
    found = compare([art], [page(src)], lambda t: encode(stub_encoder)(t), masked_similarity=0.8, min_overlap=0.6)
    assert [f.kind for f in found] == ["match"]


class Recorder:
    def __init__(self):
        self.calls = []

    def translate(self, text, src, tgt):
        self.calls.append((src, tgt))
        return "Kerajaan menaikkan harga minyak RON95 esok"


def test_both_ways_searches_malay_sources_for_english_claims(static_source, make_evidence):
    """English claim, a Malay-only source and an English source. Expected: with both_ways the claim is translated
    en -> ms and the Malay source is searched as "(ms)"; without it (the default) the Malay source is skipped."""
    ms_src = static_source("sebenarnya", [make_evidence("Harga RON95 naik esok", lang="ms", url="https://s/1")],
                           languages=("ms",))
    en_src = static_source("news", [make_evidence("RON95 price rises", url="https://n/1")], languages=("en", "ms"))
    t = Recorder()
    r = EvidenceRetriever([ms_src, en_src], use_cache=False, strategy="v2", translator=t, both_ways=True).retrieve(
        "The government will raise the price of RON95 petrol tomorrow", "en")
    assert t.calls == [("en", "ms")] and r.query_ms and "sebenarnya (ms)" in r.source_status
    assert {e.url for e in r.evidence} == {"https://s/1", "https://n/1"}

    t0 = Recorder()
    r0 = EvidenceRetriever([ms_src, en_src], use_cache=False, strategy="v2", translator=t0).retrieve(
        "The government will raise the price of RON95 petrol tomorrow", "en")
    assert t0.calls == [] and r0.source_status["sebenarnya"] == "skipped" and not r0.query_ms


def test_final_is_the_default_with_its_dev_tuned_fusion():
    """Expected: final is the default; compared with v3 it adds the clause NLI, the Malay search and the figure check,
    and its fusion is the one tuned on dev in notebook 24 (reports/v10/summary.json)."""
    import json
    from src.config import ROOT
    spec, base = SYSTEM_VERSIONS["final"], SYSTEM_VERSIONS["v3"]
    assert SYSTEM_VERSION == "final"
    tuned = json.loads((ROOT / "reports" / "v10" / "summary.json").read_text())["tuned_fusion"]
    f = spec["fusion"]
    assert (f["w1"], f["aggregation"], f["similarity_power"], f["no_evidence_margin"]) == (
        tuned["FUSION_W1"], tuned["CLAIM_AGGREGATION"], tuned["SIMILARITY_POWER"], tuned["NO_EVIDENCE_MARGIN"])
    assert spec["nli"] == "clauses" and spec["retrieval_both_ways"] and spec["classifier"] == base["classifier"]
    assert "figure_check" not in base and "retrieval_both_ways" not in base


def test_figure_conflict_score_and_guard(monkeypatch):
    """score = 0.5 x (1 - s), s = 1 - (1 - p)^k. Expected: for any precision in (0, 1] and k >= 1 the score is at or
    below the plus version's False threshold, and more sources lower it; a precision of 0 (or above 1) makes the
    pipeline refuse to start."""
    import pytest
    from src.pipeline import MisinformationPipeline
    spec = SYSTEM_VERSIONS["final"]
    fc = spec["figure_check"]
    assert 0 < fc["precision"] <= 1
    score = lambda p, k: 0.5 * (1 - (1 - (1 - p) ** k))
    for p in (0.01, 0.5, fc["precision"], 0.9, 1.0):
        assert score(p, 1) <= spec["fusion"]["false_threshold"] and score(p, 2) <= score(p, 1)
    for bad in (0.0, 1.5):
        monkeypatch.setitem(fc, "precision", bad)
        with pytest.raises(ValueError):
            MisinformationPipeline(version="final")


def test_precision_is_the_targeted_test_measurement():
    """Expected: each rule set's precision is the Laplace-smoothed precision measured for it (V1: notebook 26,
    reports/v11; V2, used by the final system: notebook 27 on a fresh batch, reports/v12)."""
    import json
    from src.config import FIGURE_CHECK_PARAMS, FIGURE_CHECK_PARAMS_V1, ROOT
    for params, folder in ((FIGURE_CHECK_PARAMS_V1, "v11"), (FIGURE_CHECK_PARAMS, "v12")):
        saved = json.loads((ROOT / "reports" / folder / "figure_check_targeted_summary.json").read_text())
        assert saved["precision_laplace"] == round((saved["right_flags"] + 1) / (saved["flags"] + 2), 4)
        assert params["precision"] == saved["precision_laplace"]
    assert SYSTEM_VERSIONS["final"]["figure_check"] is FIGURE_CHECK_PARAMS



# ------------------------------------------------------------------ figure check v2 options (2026-12-14)
def test_multiset_counts_repeated_figures():
    """'Mass Rapid Transit 5 (MRT3)' vs 'Mass Rapid Transit 3 (MRT3)'. Expected: as sets the 3 of MRT3 hides the
    change (no finding); paired one to one it is a conflict. A figure repeated only on the page is still a match."""
    a, b = figures("Mass Rapid Transit 5 (MRT3) project"), figures("Mass Rapid Transit 3 (MRT3) project")
    assert classify(a, b) is None and classify(a, b, multiset=True) == "conflict"
    assert classify(figures("Transit 3 project"), figures("Transit 3 (MRT3) project"), multiset=True) == "match"


def test_unglue_splits_sentences_without_a_space():
    """Expected: 'Ahad.Suruhanjaya' is split, decimals, 'U.S.' and normal sentences are not."""
    assert unglue(["ujian pada Ahad.Suruhanjaya Komunikasi berkata."]) == ["ujian pada Ahad.", "Suruhanjaya Komunikasi berkata."]
    assert unglue(["Up 2.5 per cent in the U.S. this year."]) == ["Up 2.5 per cent in the U.S. this year."]


NSTP_HTML = ('<html><head><meta name="description" content="Short summary."></head><body>'
             '<article-component :article=\'{"body": "<p>SEREMBAN: The homes range from 442 to 645 sq m in size and '
             'there are 40 of them in a quiet hilltop setting.</p><p>Prices start from RM2.1 million for the smallest '
             'two-storey unit, the developer said today in a statement.</p>"}\'></article-component></body></html>')


def test_extractor_v2_reads_nstp_json_and_v1_is_unchanged():
    """An NSTP page with the article only in <article-component :article>. Expected: v1 finds no body (as before);
    v2 returns both body sentences."""
    assert extract(NSTP_HTML, "https://www.nst.com.my/x").sentences == []
    v2 = extract(NSTP_HTML, "https://www.nst.com.my/x", "v2").sentences
    assert len(v2) == 2 and v2[1].startswith("Prices start from RM2.1 million")


def test_extractor_v2_unescapes_unglues_and_reads_the_provider():
    """A Yahoo page whose JSON-LD names Malay Mail as provider, with an escaped quote and glued sentences.
    Expected: provider_url is Malay Mail's, entities are unescaped and the sentences split; a non-aggregator page
    naming a provider gets no provider_url."""
    import json as _json
    ld = {"@type": "NewsArticle", "provider": {"name": "Malay Mail", "url": "https://www.malaymail.com/"},
          "articleBody": "Malaysia will repatriate about 1,450 Myanmar immigration detainees tomorrow, the Home Ministry "
                         "said in a statement issued in the capital.&amp;ldquo;Refugees and asylum seekers will be "
                         "excluded from the operation this week,&amp;rdquo; he told reporters here."}
    page = f'<html><head><script type="application/ld+json">{_json.dumps(ld)}</script></head><body></body></html>'
    p = extract(page, "https://malaysia.news.yahoo.com/a.html", "v2")
    assert p.provider_url == "https://www.malaymail.com/"
    assert len(p.sentences) == 2 and p.sentences[1].startswith("“Refugees")
    assert extract(page, "https://www.example.com/a.html", "v2").provider_url == ""


class Pages:
    def __init__(self, pages):
        self.pages, self.urls = pages, []

    def fetch(self, url):
        self.urls.append(url)
        return self.pages[url]


CRED = {"reuters.com": 0.95, "malaysia.news.yahoo.com": 0.5, "wikipedia.org": 0.75, "https://www.malaymail.com/": 0.85}


def cands():
    return [{"url": "https://w/1", "similarity": 0.9, "domain": "wikipedia.org", "source": "wikipedia", "title": "W"},
            {"url": "https://y/1", "similarity": 0.92, "domain": "malaysia.news.yahoo.com", "source": "google_news", "title": "Y"},
            {"url": "https://r/1", "similarity": 0.65, "domain": "reuters.com", "source": "google_news", "title": "R"}]


def test_check_v1_and_v2_page_selection(stub_encoder):
    """Wikipedia (0.9), a Yahoo copy of Malay Mail (0.92, own credibility 0.5) and Reuters (0.65).
    Expected: V1 rules fetch only Wikipedia (Yahoo not credible, Reuters below 0.75); V2 rules skip Wikipedia, fetch
    Yahoo and Reuters, count Yahoo as Malay Mail (0.85) and find the conflict on its page."""
    from src.config import FIGURE_CHECK_PARAMS, FIGURE_CHECK_PARAMS_V1
    pages = {"https://w/1": Page("https://w/1", sentences=["Other text without the sentence at all."]),
             "https://y/1": Page("https://y/1", sentences=[ORIGINAL], provider_url="https://www.malaymail.com/"),
             "https://r/1": Page("https://r/1", sentences=["Unrelated line."])}
    cred = lambda d: CRED.get(d, 0.5)
    f1 = Pages(pages)
    r1 = check([ALTERED], cands(), f1.fetch, encode(stub_encoder), cred, FIGURE_CHECK_PARAMS_V1)
    assert f1.urls == ["https://w/1"] and r1["status"] == "no_comparable_sentence"
    f2 = Pages(pages)
    r2 = check([ALTERED], cands(), f2.fetch, encode(stub_encoder), cred, FIGURE_CHECK_PARAMS)
    assert sorted(f2.urls) == ["https://r/1", "https://y/1"] and r2["status"] == "conflict"
    assert r2["conflicts"][0]["domain"] == "malaymail.com" and r2["conflicts"][0]["credibility"] == 0.85
    assert {"domain": "malaymail.com", "via": "malaysia.news.yahoo.com"}.items() <= r2["sources"][0].items()


def test_aggregator_page_without_a_credible_provider_is_not_compared(stub_encoder):
    """A Yahoo page that names no provider. Expected: fetched (aggregator) but not compared: its own credibility
    0.5 is below the minimum, so no conflict."""
    from src.config import FIGURE_CHECK_PARAMS
    pages = {"https://y/1": Page("https://y/1", sentences=[ORIGINAL])}
    r = check([ALTERED], cands()[1:2], Pages(pages).fetch, encode(stub_encoder), lambda d: CRED.get(d, 0.5),
              FIGURE_CHECK_PARAMS)
    assert r["pages_tried"] == 1 and r["pages_read"] == 0 and r["status"] == "no_page"
