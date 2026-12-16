"""Integration (fast, offline): the FastAPI backend and dashboard (api/) around a pipeline with stub models.

The real pipeline class is used; only the classifier, encoder, NLI and evidence source are stubs, and the request
log is a temporary SQLite file.
"""
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.credibility.scorer import CredibilityScorer
from src.matching.semantic import SemanticMatcher
from src.nli.verifier import NLIVerifier
from src.pipeline import UNSUPPORTED, MisinformationPipeline
from src.retrieval.retriever import EvidenceRetriever
from tests.integration.test_pipeline_wiring import EN_ARTICLE, MS_ARTICLE, ZH_ARTICLE, StubClassifier


class FailingClassifier(StubClassifier):
    def predict(self, text, lang, n_terms=5):
        raise RuntimeError("C:/secret/path/model.joblib is corrupt")


@pytest.fixture
def client_for(tmp_path, static_source, stub_encoder, stub_nli, make_evidence):
    def _client(p=0.7, classifier=None):
        ev = make_evidence("Eiffel Tower is located in Paris France", url="https://www.reuters.com/a", domain="reuters.com")
        pipe = MisinformationPipeline(classifier=classifier or StubClassifier(p),
                                      retriever=EvidenceRetriever([static_source("static", [ev])], use_cache=False),
                                      matcher=SemanticMatcher(encoder=stub_encoder),
                                      verifier=NLIVerifier(predictor=stub_nli), scorer=CredibilityScorer())
        return TestClient(create_app(pipeline=pipe, db_path=tmp_path / "requests.sqlite3", preload=False))
    return _client


def test_dashboard_page_system_info_and_health(client_for):
    """GET /, /system, /health. Expected: the dashboard HTML, the running system's fusion settings, status ok."""
    with client_for() as c:
        page = c.get("/")
        assert page.status_code == 200 and "Misinformation Checker" in page.text
        assert c.get("/static/app.js").status_code == 200
        info = c.get("/system").json()
        pipe = c.app.state.pipeline
        assert info["system_version"] == pipe.version
        assert (info["w1"], info["w2"]) == (pipe.fusion_params["w1"], pipe.fusion_params["w2"])
        assert info["min_words"] == 50 and info["languages"] == ["en", "ms"]
        assert c.get("/health").json()["status"] == "ok"


def test_example_articles_are_served_and_checkable(client_for):
    """GET /static/examples.json (scripts/build_dashboard_examples.py). Expected: one example per language x label,
    each with its known label and an article long enough for the pipeline (validate() accepts it)."""
    with client_for() as c:
        examples = c.get("/static/examples.json").json()
        assert {(e["lang"], e["label"]) for e in examples} == {("en", "Real"), ("en", "Fake"), ("ms", "Real"), ("ms", "Fake")}
        for e in examples:
            assert {"id", "name", "source", "title", "article"} <= set(e)
            c.app.state.pipeline.validate(e["article"])


def test_verify_returns_the_full_result_and_logs_it(client_for):
    """POST /verify with an English article supported by a Reuters passage (P = 0.7).
    Expected: verdict True with the score breakdown, claims and evidence, and one logged check in /stats."""
    with client_for(p=0.7) as c:
        r = c.post("/verify", json={"article": EN_ARTICLE})
        assert r.status_code == 200
        body = r.json()
        assert body["verdict"] == "True" and body["language"] == "en" and body["request_id"] == 1
        assert body["fusion"]["p_real"] == 0.7 and body["fusion"]["evidence_score"] is not None
        assert len(body["claims"]) == 3 and body["evidence"][0]["credibility_category"] == "trusted"
        assert body["explanation"] and "article" not in body
        stats = c.get("/stats").json()
        assert stats["total_checks"] == 1 and stats["by_language"]["en"]["True"] == 1
        assert stats["recent"][0]["preview"].startswith("The Eiffel Tower") and len(stats["per_day"]) == 14
        assert stats["per_day"][-1]["count"] == 1


def test_malay_article_is_checked(client_for):
    """POST /verify with a Malay article. Expected: language ms and a logged Malay check."""
    with client_for(p=0.3) as c:
        body = c.post("/verify", json={"article": MS_ARTICLE}).json()
        assert body["language"] == "ms"
        assert sum(c.get("/stats").json()["by_language"]["ms"].values()) == 1


def test_short_article_is_rejected_with_a_readable_message(client_for):
    """A 6-word input. Expected: 400 with the pipeline's reason, logged as rejected, not counted as a check."""
    with client_for() as c:
        r = c.post("/verify", json={"article": "This is far too short to check."})
        assert r.status_code == 400 and "at least 50 words" in r.json()["detail"]
        stats = c.get("/stats").json()
        assert stats["rejected"] == 1 and stats["total_checks"] == 0


def test_empty_article_fails_request_validation(client_for):
    """An empty string. Expected: 422 from the request schema; the pipeline is not called."""
    with client_for() as c:
        assert c.post("/verify", json={"article": ""}).status_code == 422
        assert c.post("/verify", json={}).status_code == 422


def test_unsupported_language_is_answered_not_failed(client_for):
    """A Chinese article. Expected: 200 with verdict 'Unsupported language' and no fusion result."""
    with client_for() as c:
        body = c.post("/verify", json={"article": ZH_ARTICLE}).json()
        assert body["verdict"] == UNSUPPORTED and body["claims"] == []


def test_component_failure_gives_500_without_internal_details(client_for):
    """The classifier raises. Expected: 500 with a generic message (no file path), logged as an error."""
    with client_for(classifier=FailingClassifier()) as c:
        r = c.post("/verify", json={"article": EN_ARTICLE})
        assert r.status_code == 500 and "secret" not in r.json()["detail"]
        assert c.get("/stats").json()["errors"] == 1
