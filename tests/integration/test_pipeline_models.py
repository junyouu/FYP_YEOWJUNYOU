"""Integration (slow): the full pipeline with the REAL models and fixed evidence.

Real language detector, EN/MS classifiers, claim extractor, multilingual sentence-transformer,
XLM-R NLI and credibility scorer. Only the internet sources are replaced by fixed evidence, so
the results are repeatable. Verdict accuracy is measured separately on the end-to-end test set
(notebook 09); these tests check that each real model does its job inside the pipeline.
"""
import pytest

from src.credibility.scorer import CredibilityScorer
from src.matching.semantic import SemanticMatcher
from src.nli.verifier import NLIVerifier
from src.pipeline import MisinformationPipeline
from src.retrieval.base import Evidence
from src.retrieval.retriever import EvidenceRetriever

from .conftest import summarise

pytestmark = pytest.mark.slow

EIFFEL = Evidence("wikipedia", "Eiffel Tower", "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars "
                  "in Paris, France. It was designed by Gustave Eiffel's company and completed in 1889.",
                  "https://en.wikipedia.org/wiki/Eiffel_Tower", "en.wikipedia.org", "en")
RON95_MS = Evidence("sebenarnya", "Harga RON95 naik esok", "Kementerian Kewangan menafikan dakwaan bahawa harga RON95 "
                    "akan dinaikkan esok. Harga runcit RON95 kekal pada RM2.05 seliter.",
                    "https://sebenarnya.my/ron95", "sebenarnya.my", "ms", title_is_claim=True)
HOLIDAY_MS = Evidence("google_news", "Kerajaan umum 1 Disember cuti umum tambahan seluruh negara", "",
                      "https://www.bernama.com/bm/x", "bernama.com", "ms")
UNRELATED = Evidence("wikipedia", "Nasi lemak", "Nasi lemak is a Malay dish of rice cooked in coconut milk.",
                     "https://en.wikipedia.org/wiki/Nasi_lemak", "en.wikipedia.org", "en")

EIFFEL_PARIS = """The Eiffel Tower is located in Paris, France
PARIS: The Eiffel Tower is located in Paris and was completed in 1889 for the World's Fair. The wrought-iron \
tower was designed by the company of engineer Gustave Eiffel. It attracts about six million visitors every \
year, according to its operator. Officials said the monument will remain open throughout the summer season."""

RON95_ARTICLE = """Harga RON95 akan dinaikkan esok
KUALA LUMPUR: Harga petrol RON95 akan dinaikkan esok kepada RM3.50 seliter, menurut mesej yang tular di media \
sosial. Mesej itu mendakwa Kementerian Kewangan telah meluluskan kenaikan tersebut dalam mesyuarat semalam. \
Orang ramai diminta mengisi minyak kenderaan mereka sebelum tengah malam ini. Pesanan itu turut meminta semua \
pengguna menyebarkan maklumat tersebut kepada keluarga dan rakan-rakan."""

HOLIDAY_ARTICLE = """Kerajaan umum 1 Disember cuti umum tambahan
PUTRAJAYA: Kerajaan mengumumkan 1 Disember sebagai cuti umum tambahan di seluruh negara. Perdana Menteri \
berkata keputusan itu dibuat dalam mesyuarat Kabinet pada Rabu bagi meraikan kejayaan atlet negara. Semua \
sekolah dan pejabat kerajaan akan ditutup pada hari tersebut. Majikan sektor swasta juga digalakkan \
memberikan cuti kepada pekerja mereka sempena sambutan itu."""




@pytest.fixture(scope="module")
def models():
    """Load the heavy models once for every test in this module."""
    return {"matcher": SemanticMatcher(), "verifier": NLIVerifier(), "scorer": CredibilityScorer()}


@pytest.fixture
def pipeline(models, static_source):
    def _make(*items):
        src = static_source("fixed", items, languages=("en", "ms"))
        src.search = lambda query, lang, max_results=5: list(items)          # same evidence for any claim
        # the original system (v1): these tests document its behaviour
        return MisinformationPipeline(retriever=EvidenceRetriever([src], use_cache=False), version="v1", **models)
    return _make


def test_english_article_supported_by_evidence(pipeline, record):
    """English article whose main claim matches a Wikipedia passage.
    Expected: routed to the EN classifier, at least one entailment, evidence score > 0.6, and the
    evidence pulls the final score above the classifier's P."""
    r = pipeline(EIFFEL).verify(EIFFEL_PARIS)
    assert r.language == "en" and r.classifier is not None and len(r.claims) >= 2
    assert any(e["nli_label"] == "entailment" for e in r.evidence)
    assert r.fusion["evidence_score"] > 0.6
    assert r.final_score > r.classifier["p_real"]
    record(scenario="EN article, supporting Wikipedia evidence", **summarise(r))


def test_malay_article_refuted_by_fact_check(pipeline, record):
    """Malay article repeating a RON95 price hoax; sebenarnya.my denies it.
    Expected: routed to the MS classifier, a contradiction from the fact-checker, evidence score < 0.5,
    verdict not True."""
    r = pipeline(RON95_MS).verify(RON95_ARTICLE)
    assert r.language == "ms" and r.classifier is not None
    assert any(e["nli_label"] == "contradiction" and e["credibility_category"] == "fact_checker" for e in r.evidence)
    assert r.fusion["evidence_score"] < 0.5 and r.verdict != "True"
    record(scenario="MS article, sebenarnya.my fact-check refutes it", **summarise(r))


def test_malay_article_supported_by_news(pipeline, record):
    """Malay article about an extra public holiday; a Bernama headline reports the same.
    Expected: language ms, entailment for the main claim, evidence score > 0.5."""
    r = pipeline(HOLIDAY_MS).verify(HOLIDAY_ARTICLE)
    assert r.language == "ms"
    assert any(e["nli_label"] == "entailment" for e in r.evidence)
    assert r.fusion["evidence_score"] > 0.5
    record(scenario="MS article, supporting Bernama headline", **summarise(r))


def test_irrelevant_evidence_is_filtered_out(pipeline, record):
    """Only an unrelated passage (nasi lemak) is retrieved.
    Expected: semantic matching drops it, and fusion falls back to the classifier."""
    r = pipeline(UNRELATED).verify(EIFFEL_PARIS)
    assert r.evidence == []
    assert "no relevant evidence: classifier only" in r.fusion["notes"]
    record(scenario="Only irrelevant evidence (filtered by semantic matching)", **summarise(r))


def test_low_credibility_source_has_less_influence(pipeline, record):
    """Same refutation published by Reuters vs an Iffy-listed site, next to a supporting Wikipedia passage.
    Expected: the article scores higher when the refutation comes from the low-credibility site."""
    refute = "The Eiffel Tower was moved from Paris to London in 2020."
    trusted = Evidence("google_news", refute, "", "https://www.reuters.com/x", "reuters.com", "en")
    junk = Evidence("google_news", refute, "", "https://100percentfedup.com/x", "100percentfedup.com", "en")
    a = pipeline(EIFFEL, trusted).verify(EIFFEL_PARIS)
    b = pipeline(EIFFEL, junk).verify(EIFFEL_PARIS)
    assert b.final_score > a.final_score
    record(scenario="Same refutation from Reuters vs an Iffy-listed site",
           article=EIFFEL_PARIS.splitlines()[0], final_with_reuters=a.final_score, final_with_iffy_site=b.final_score)
