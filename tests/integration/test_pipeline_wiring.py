"""Integration (fast): all components connected, with stub encoder / NLI / classifier.

Checks that data flows correctly between components for a full article (language detection ->
classifier -> claim extraction -> retrieval -> matching -> NLI -> credibility -> fusion) and that
the pipeline handles edge cases (unsupported language, failing sources, no evidence, bad input).
"""
import pytest

from src.classifier.predictor import ClassifierResult
from src.credibility.scorer import CredibilityScorer
from src.matching.semantic import SemanticMatcher
from src.nli.verifier import NLIVerifier
from src.pipeline import UNSUPPORTED, MisinformationPipeline
from src.retrieval.retriever import EvidenceRetriever

EN_ARTICLE = """The Eiffel Tower is located in Paris, France
PARIS: The Eiffel Tower is located in Paris and was completed in 1889 for the World's Fair. \
The wrought-iron tower was designed by the company of engineer Gustave Eiffel. \
It is 330 metres tall and attracts about six million visitors every year, according to its operator. \
Officials said the monument will remain open throughout the summer season."""

MS_ARTICLE = """Kerajaan akan menaikkan harga RON95 esok
KUALA LUMPUR: Kerajaan akan menaikkan harga RON95 esok kepada RM3.50 seliter, menurut mesej yang tular di \
media sosial. Mesej itu mendakwa Kementerian Kewangan telah meluluskan kenaikan tersebut dalam mesyuarat \
semalam. Orang ramai diminta mengisi minyak kenderaan mereka sebelum tengah malam ini. Pesanan itu turut \
meminta semua pengguna menyebarkan maklumat tersebut kepada keluarga dan rakan-rakan."""

ZH_ARTICLE = ("新冠疫苗含有芯片的说法在社交媒体上广泛流传。卫生部表示这种说法完全错误，没有任何科学依据。"
              "专家指出，疫苗的成分已经公开，并经过严格的安全测试。 " * 4)


class StubClassifier:
    def __init__(self, p=0.5):
        self.p, self.calls = p, []

    def predict(self, text, lang, n_terms=5):
        self.calls.append(lang)
        return ClassifierResult(lang, self.p, "real" if self.p >= 0.5 else "fake", text.lower(), {})


@pytest.fixture
def build(static_source, stub_encoder, stub_nli):
    def _build(items=(), p=0.5, extra_sources=(), **kw):
        clf = StubClassifier(p)
        src = static_source("static", items)
        pipe = MisinformationPipeline(classifier=clf,
                                      retriever=EvidenceRetriever([src, *extra_sources], use_cache=False),
                                      matcher=SemanticMatcher(encoder=stub_encoder),
                                      verifier=NLIVerifier(predictor=stub_nli), scorer=CredibilityScorer(), **kw)
        return pipe, clf, src
    return _build


def test_supporting_evidence_from_trusted_source_gives_true(build, make_evidence, record):
    """English article; a Reuters passage supports its main claim; classifier P = 0.7.
    Expected: language en, the EN classifier is called once, every claim is searched, verdict True,
    and each evidence row carries its claim, NLI scores and credibility."""
    ev = make_evidence("Eiffel Tower is located in Paris France", url="https://www.reuters.com/a", domain="reuters.com")
    pipe, clf, src = build([ev], p=0.7)
    r = pipe.verify(EN_ARTICLE)
    assert r.verdict == "True" and r.language == "en" and clf.calls == ["en"]
    assert len(r.claims) == len(src.calls) == 3                        # one search per extracted claim
    assert all(e["credibility_category"] == "trusted" for e in r.evidence)
    assert {"claim", "passage", "similarity", "nli_scores", "support", "credibility", "credibility_reason",
            "url"} <= set(r.evidence[0])
    record(article=r.article[:80], verdict=r.verdict, final_score=r.final_score, n_claims=len(r.claims))


def test_refuting_fact_check_gives_false(build, make_evidence, record):
    """Malay article repeating a fuel-price hoax; sebenarnya.my says the claim is false; P = 0.4.
    Expected: language ms, the MS classifier is used, evidence is from a fact-checker, verdict False."""
    ev = make_evidence("Kerajaan menaikkan harga RON95 esok adalah tidak benar dan palsu", url="https://sebenarnya.my/x",
                       domain="sebenarnya.my", lang="ms")
    pipe, clf, _ = build([ev], p=0.4)
    r = pipe.verify(MS_ARTICLE)
    assert r.language == "ms" and clf.calls == ["ms"]
    assert r.verdict == "False" and r.evidence[0]["credibility_category"] == "fact_checker"
    record(article=r.article[:80], verdict=r.verdict, final_score=r.final_score, n_claims=len(r.claims))


def test_low_credibility_source_counts_less_than_trusted_source(build, make_evidence):
    """Same refuting passage from Reuters (trusted) vs an Iffy-listed site, plus one supporting BBC passage.
    Expected: the article scores higher when the refutation comes from the low-credibility site."""
    text = "Eiffel Tower is not located in Paris"
    trusted = make_evidence(text, url="https://www.reuters.com/x", domain="reuters.com")
    junk = make_evidence(text + " France", url="https://100percentfedup.com/x", domain="100percentfedup.com")
    support = make_evidence("Eiffel Tower is located in Paris France landmark", url="https://www.bbc.com/x",
                            domain="bbc.com")
    a = build([trusted, support])[0].verify(EN_ARTICLE)
    b = build([junk, support])[0].verify(EN_ARTICLE)
    assert b.final_score > a.final_score


def test_unsupported_language_stops_before_classifier_and_retrieval(build, record):
    """Chinese article. Expected: verdict 'Unsupported language'; classifier and sources never called."""
    pipe, clf, src = build()
    r = pipe.verify(ZH_ARTICLE)
    assert r.verdict == UNSUPPORTED and r.language == "other"
    assert clf.calls == [] and src.calls == []
    record(article=r.article[:40], verdict=r.verdict, language=r.language)


def test_no_relevant_evidence_falls_back_to_classifier(build, make_evidence):
    """Only unrelated evidence (a noodle recipe); classifier P = 0.95.
    Expected: no evidence passes matching, fusion uses the classifier only, verdict True, explanation says so."""
    pipe, _, _ = build([make_evidence("Completely unrelated cooking recipe for noodles")], p=0.95)
    r = pipe.verify(EN_ARTICLE)
    assert r.evidence == [] and r.verdict == "True"
    assert "no relevant evidence: classifier only" in r.fusion["notes"]
    assert "no closely matching evidence" in r.explanation


def test_failing_source_is_reported_and_pipeline_still_answers(build, make_evidence, static_source):
    """One source raises a timeout for every claim. Expected: its status is 'error' for each claim,
    the working source reports 'ok', and the article still gets a verdict."""
    ev = make_evidence("Eiffel Tower is located in Paris France", domain="reuters.com")
    broken = static_source("broken", error=TimeoutError("api down"))
    pipe, _, _ = build([ev], p=0.7, extra_sources=[broken])
    r = pipe.verify(EN_ARTICLE)
    statuses = r.source_status["broken"].split("; ")
    assert len(statuses) == 3 and all(s.startswith("error") for s in statuses)
    assert r.source_status["static"].startswith("ok") and r.verdict == "True"


def test_claim_aggregation_setting_reaches_fusion(build, make_evidence):
    """fusion_params={'aggregation': 'min'} passed to the pipeline.
    Expected: the setting is used by fusion and reported in the result."""
    pipe, _, _ = build([make_evidence("Eiffel Tower is located in Paris France", domain="reuters.com")],
                       fusion_params={"aggregation": "min", "w1": 0.3, "w2": 0.7})
    r = pipe.verify(EN_ARTICLE)
    assert r.fusion["w1"] == 0.3 and r.fusion["w2"] == 0.7


def test_result_contains_claims_timings_and_explanation(build, make_evidence):
    """Article with extra spaces and blank lines.
    Expected: whitespace normalised (headline line kept), per-claim query and evidence counts, timings for
    every stage, weights summing to 1, and an explanation."""
    pipe, _, _ = build([make_evidence("Eiffel Tower is located in Paris France", domain="reuters.com")])
    r = pipe.verify("\n\n  " + EN_ARTICLE.replace("Paris,", "Paris,   ") + "  \n\n")
    assert r.article.splitlines()[0] == "The Eiffel Tower is located in Paris, France"
    assert all({"text", "query", "n_retrieved", "n_evidence", "evidence_raw"} <= set(c) for c in r.claims)
    assert set(r.timings_s) == {"language_detection", "classifier", "claim_extraction", "retrieval",
                                "semantic_matching", "figure_check", "nli", "credibility", "fusion", "total"}
    assert "key claim(s) were checked" in r.explanation
    assert r.fusion["w1"] + r.fusion["w2"] == pytest.approx(1)


@pytest.mark.parametrize("bad", ["", "   ", None, 42, "Vaccines cause autism", "word " * 49, "word " * 5001])
def test_invalid_input_rejected(build, bad):
    """Empty, non-text, a short claim, 49 words and 5,001 words.
    Expected: ValueError (the system verifies articles of 50-5,000 words)."""
    with pytest.raises(ValueError):
        build()[0].verify(bad)


def test_fifty_word_article_is_accepted(build):
    """Exactly 50 words (the minimum). Expected: accepted and verified (no ValueError)."""
    text = "The Eiffel Tower is located in Paris and attracts many visitors every year. " * 4
    text = " ".join(text.split()[:50])
    assert build()[0].verify(text).language == "en"


# ---------------------------------------------------------------- system versions (v1 original, v2 improved)
from src.config import FUSION_PARAMS_V1, NLI_VERSIONS, SYSTEM_VERSION, SYSTEM_VERSIONS  # noqa: E402


def test_versions_select_their_components():
    """MisinformationPipeline(version=...) for v1 and v2 (models are built lazily, so nothing heavy loads).
    Expected: v1 = original classifier, retrieval v1, v1 fusion parameters; v2 = improved classifier,
    retrieval v2 and its own fusion parameters; the default is config.SYSTEM_VERSION."""
    v1, v2 = MisinformationPipeline(version="v1"), MisinformationPipeline(version="v2")
    assert v1.classifier.version == "original" and v1.retriever.strategy == "v1"
    assert v1.fusion_params == FUSION_PARAMS_V1
    assert v2.classifier.version == "improved" and v2.retriever.strategy == "v2"
    assert v2.fusion_params == SYSTEM_VERSIONS["v2"]["fusion"]
    assert MisinformationPipeline().version == SYSTEM_VERSION
    with pytest.raises(ValueError):
        MisinformationPipeline(version="v9")


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_contradiction_weight_of_each_version_is_applied(build, make_evidence, version):
    """English article; a general (non-fact-check) source contradicts it. Expected: every evidence row's support
    is P(entail) - w * P(contradict), with w = 1 for v1 and the v2 weight for v2."""
    ev = make_evidence("The Eiffel Tower is not located in Paris France", url="https://en.wikipedia.org/x",
                       domain="wikipedia.org")
    pipe, _, _ = build([ev], p=0.6, version=version)
    r = pipe.verify(EN_ARTICLE)
    w = NLI_VERSIONS[SYSTEM_VERSIONS[version]["nli"]]["contradiction_weight"]
    assert r.evidence
    for e in r.evidence:
        s = e["nli_scores"]
        assert e["support"] == pytest.approx(s["entailment"] - w * s["contradiction"], abs=1e-4)


# ---------------------------------------------------------------- removed and renamed versions (2026-12-14)
@pytest.mark.parametrize("version", ["v3_cautious", "malay_hoax", "malay_hoax_clauses", "malay_hoax_fulltext",
                                     "malay_hoax_fulltext_wide", "malay_hoax_clauses_plus"])
def test_removed_or_renamed_versions_are_rejected(version):
    """The old Version 3 (removed after notebook 15), the experiments removed on 2026-12-14 and the old names of v3
    and final. Expected: asking for them is an error, not a silent fallback. (The name "v3" now means the former
    malay_hoax.)"""
    with pytest.raises(ValueError):
        MisinformationPipeline(version=version)


# ---------------------------------------------------------------- "clauses" NLI option of the final system
def test_final_records_the_nli_reading_and_v3_does_not(build, make_evidence):
    """English article with one passage, run with final and with v3.
    Expected: final's evidence rows say which reading was used (claim / main_clause / reversed) and the text read;
    v3's rows have no such fields."""
    ev = make_evidence("Eiffel Tower is located in Paris France", url="https://www.reuters.com/a", domain="reuters.com")
    r_fin = build([ev], p=0.7, version="final")[0].verify(EN_ARTICLE)
    r_v3 = build([ev], p=0.7, version="v3")[0].verify(EN_ARTICLE)
    assert r_fin.evidence and r_v3.evidence
    assert all(e["nli_reading"] in ("claim", "main_clause", "reversed") and e["nli_text"] for e in r_fin.evidence)
    assert not any("nli_reading" in e for e in r_v3.evidence)


# ---------------------------------------------------------------- figure check (final system)
from src.retrieval.fulltext import Page  # noqa: E402


class StubFigurePage:
    """The Reuters page states the article's 1889 sentence with another year."""
    def __init__(self, year="1889"):
        self.year, self.urls = year, []

    def fetch(self, url):
        self.urls.append(url)
        return Page(url="https://www.reuters.com/full", description="",
                    sentences=[f"PARIS: The Eiffel Tower is located in Paris and was completed in {self.year} for the "
                               "World's Fair."])


def test_figure_check_marks_changed_figures_false(build, make_evidence, monkeypatch):
    """English article (P = 0.9) with a supporting Reuters headline; the Reuters page has the article's sentence
    with 1899 instead of 1889. Expected: final gives False with the override recorded and the conflict listed,
    score 0.5 x (1 - precision); with the same year it stays True and reports a match; v3 fetches nothing."""
    monkeypatch.setitem(SYSTEM_VERSIONS["final"], "figure_check",
                        {**SYSTEM_VERSIONS["final"]["figure_check"], "min_similarity": 0.5})
    reuters = make_evidence("Eiffel Tower is located in Paris France", url="https://www.reuters.com/a", domain="reuters.com",
                            source="google_news")
    f = StubFigurePage("1899")
    r = build([reuters], p=0.9, version="final", fulltext_fetcher=f)[0].verify(EN_ARTICLE)
    ov = r.fusion["override"]
    assert r.verdict == "False" and ov["rule"] == "figure_check" and r.final_score < 0.49
    p = SYSTEM_VERSIONS["final"]["figure_check"]["precision"]
    assert ov["sources"] == 1 and ov["strength"] == round(p, 4)           # one source: s = 1 - (1 - p)^1 = p
    assert r.final_score == round(0.5 * (1 - ov["strength"]), 4) and r.confidence == round(ov["strength"], 4)
    assert r.figure_check["status"] == "conflict" and r.figure_check["conflicts"][0]["source_numbers"] == ["1899"]
    assert "Figure check" in r.explanation

    ok = build([reuters], p=0.9, version="final", fulltext_fetcher=StubFigurePage())[0].verify(EN_ARTICLE)
    assert ok.verdict == "True" and ok.figure_check["status"] == "match" and "override" not in ok.fusion

    f0 = StubFigurePage("1899")
    base = build([reuters], p=0.9, version="v3", fulltext_fetcher=f0)[0].verify(EN_ARTICLE)
    assert f0.urls == [] and base.figure_check is None and base.verdict == "True"
