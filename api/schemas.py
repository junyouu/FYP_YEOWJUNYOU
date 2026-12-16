"""Request and response models for the API (they also document /docs)."""
from pydantic import BaseModel, ConfigDict, Field

MAX_ARTICLE_CHARS = 60_000      # about 5,000 words (the pipeline's own limit) with room to spare


class VerifyRequest(BaseModel):
    article: str = Field(..., min_length=1, max_length=MAX_ARTICLE_CHARS,
                         description="Full news article in English or Malay (50 to 5,000 words). "
                                     "Put the headline on the first line.")


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")     # keep any field the pipeline adds later


class EvidenceItem(_Open):
    claim: str
    source: str
    title: str = ""
    passage: str
    url: str = ""
    domain: str = ""
    lang: str = ""
    published: str = ""
    rating: str = ""
    similarity: float
    nli_label: str
    nli_scores: dict[str, float]
    support: float
    credibility: float
    credibility_category: str
    credibility_reason: str


class ClaimItem(_Open):
    text: str
    position: int
    checkworthiness: float
    query: str = ""
    translated: str = ""
    query_en: str = ""
    n_retrieved: int
    n_evidence: int
    evidence_raw: float | None = None


class Fusion(_Open):
    verdict: str
    final_score: float
    confidence: float
    p_real: float | None
    evidence_score: float | None
    evidence_raw: float | None
    w1: float
    w2: float
    n_evidence: int
    notes: list[str] = []


class ClassifierOutput(_Open):
    p_real: float
    label: str
    top_terms: dict[str, list[tuple[str, float]]] = {}


class VerifyResponse(_Open):
    request_id: int | None = None
    system_version: str
    language: str
    language_confidence: float
    verdict: str = Field(..., description="True, False, Uncertain or Unsupported language")
    final_score: float
    confidence: float
    classifier: ClassifierOutput | None = None
    claims: list[ClaimItem] = []
    evidence: list[EvidenceItem] = []
    fusion: Fusion | dict = {}
    source_status: dict[str, str] = {}
    explanation: str = ""
    timings_s: dict[str, float] = {}


class SystemInfo(BaseModel):
    system_version: str
    w1: float
    w2: float
    true_threshold: float
    false_threshold: float
    no_evidence_margin: float
    min_words: int
    max_words: int
    claims_per_article: int
    languages: list[str]
    fact_check_api: bool = Field(..., description="Whether the Google Fact Check key is set for this server")
    models_ready: bool
