"""Integration (network + slow): the complete system against the live evidence sources.

Verdicts on live data change over time, so these tests check that every stage works end to end,
not a specific verdict (accuracy is measured on the whole end-to-end set in notebook 09).
Articles come from the evaluation set (data/eval/evaluation_articles.csv; the dashboard's four examples).
Outcomes are recorded for the report.
"""
import pandas as pd
import pytest

from src.config import ROOT
from src.pipeline import MisinformationPipeline
from src.retrieval.retriever import EvidenceRetriever

from .conftest import summarise

pytestmark = [pytest.mark.slow, pytest.mark.network]

ARTICLE_IDS = ["pf-fake-56", "en-news-14", "ms-hoax-04", "ms-news-14"]


@pytest.fixture(scope="module")
def articles():
    df = pd.read_csv(ROOT / "data" / "eval" / "evaluation_articles.csv").fillna({"title": ""}).set_index("id")
    return {i: (f"{df.at[i, 'title']}\n{df.at[i, 'text']}".strip(), df.at[i, "lang"]) for i in ARTICLE_IDS}


@pytest.fixture(scope="module")
def pipeline():
    return MisinformationPipeline(retriever=EvidenceRetriever(use_cache=False), version="v1")


@pytest.mark.parametrize("article_id", ARTICLE_IDS)
def test_live_end_to_end(pipeline, articles, record, article_id):
    """A real-claim article from the test set, verified with live Wikipedia, Google News and sebenarnya.my.
    Expected: correct language, claims extracted and searched, at least two sources answer for some
    claim, a verdict with a score in [0, 1], and every evidence row has valid NLI and credibility values."""
    text, lang = articles[article_id]
    r = pipeline.verify(text)
    assert r.language == lang and r.classifier is not None and r.claims
    answered = [s for s, status in r.source_status.items() if "ok" in status or "cached" in status]
    assert len(answered) >= 2, r.source_status
    assert r.verdict in ("True", "False", "Uncertain")
    assert 0 <= r.final_score <= 1 and r.explanation
    for e in r.evidence:
        assert e["similarity"] >= 0.35 and e["nli_label"] in ("entailment", "neutral", "contradiction")
        assert 0 <= e["credibility"] <= 1
    record(scenario=f"Live sources ({article_id})", **summarise(r))


def test_live_v2_finds_english_evidence_for_a_malay_article(articles, record):
    """Version 2 on a Malay news article (ms-news-14; until 2026-12-14 a Malay hoax of the archived 100-article set)
    with the live sources. Expected: the Malay claims are translated into English, the English sources are searched
    with the translated query, and at least one relevant English passage is found for the Malay article
    (cross-lingual retrieval)."""
    pipe = MisinformationPipeline(retriever=EvidenceRetriever(use_cache=False, strategy="v2"), version="v2")
    text, _ = articles["ms-news-14"]
    r = pipe.verify(text)
    assert r.language == "ms" and r.claims
    assert all(c["translated"] for c in r.claims) and any(c["query_en"] for c in r.claims)
    assert any(s.endswith("(en)") for s in r.source_status)
    assert any(e["lang"] == "en" for e in r.evidence), "no English evidence for the Malay article"
    record(scenario="Live v2: Malay article, English evidence via translation",
           translated=r.claims[0]["translated"], english_passages=sum(e["lang"] == "en" for e in r.evidence),
           **summarise(r))
