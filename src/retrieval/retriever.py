"""Multi-source evidence retrieval [B]: query every source in parallel and merge the results.

A failing or slow source is recorded in ``source_status`` and never breaks the request.

Strategies (both kept so they can be compared, notebook 12):
  v1  one 6-term query per claim; a 3-term fallback only when a source returns nothing.
  v2  attribution words ("didakwa", "menurut mesej tersebut", "allegedly") are dropped from the query, the
      rarest words are kept instead of the longest (src/retrieval/query.py), and
      the fact-check sources (sebenarnya.my, Google Fact Check), whose search matches all terms, are always
      searched with both the full and the short query. Malay claims are also translated into English
      (src/retrieval/translate.py) and the English sources are searched with the translated query, because
      many Malaysian hoaxes are fact-checked and reported in English. The evidence is matched against the
      original Malay claim (the matcher and NLI are multilingual).
      both_ways=True (the final system, 2026-12-13) also does the reverse: English claims are
      translated into Malay and the Malay-capable sources (sebenarnya.my, Malay Wikipedia, Google News Malaysia in
      Malay) are searched with the translation.
(Version 3's separate debunk channel was tested in notebooks 14-15, not kept, and removed:
archive/v3_removed_components/.)
"""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from src.config import EVIDENCE_CACHE, MAX_RESULTS_PER_SOURCE, RETRIEVAL_STRATEGY
from src.retrieval.base import Evidence, EvidenceSource
from src.retrieval.cache import JsonCache
from src.retrieval.query import build_query
from src.retrieval.sources import default_sources

log = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    query: str
    fallback_query: str = ""
    translated_claim: str = ""          # v2, Malay claims: the English translation searched as well
    query_en: str = ""
    query_ms: str = ""                  # both_ways, English claims: the Malay translation's query
    evidence: list[Evidence] = field(default_factory=list)
    source_status: dict = field(default_factory=dict)   # source -> "ok (n)", "cached (n)", "error: ...", "skipped"


STRATEGIES = ("v1", "v2")
BOTH_QUERIES_SOURCES = ("sebenarnya", "google_factcheck")      # v2: always searched with both queries


class EvidenceRetriever:
    def __init__(self, sources: list[EvidenceSource] | None = None, cache: JsonCache | None = None,
                 max_results: int = MAX_RESULTS_PER_SOURCE, timeout_s: float = 30, use_cache: bool = True,
                 strategy: str = RETRIEVAL_STRATEGY, translator=None, cross_lingual: bool = True,
                 both_ways: bool = False):
        """translator: a ClaimTranslator (built lazily for v2 when None); cross_lingual=False turns the English
        search for Malay claims off; both_ways=True also searches the Malay sources for English claims."""
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        self.strategy = strategy
        self.cross_lingual = cross_lingual and strategy == "v2"
        self.both_ways = both_ways and self.cross_lingual
        self._translator = translator
        self._translator_lock = threading.Lock()      # claims are retrieved in parallel: build the model once
        self.sources = sources if sources is not None else default_sources(version=self.strategy)
        self.cache = cache if cache is not None else (JsonCache(EVIDENCE_CACHE) if use_cache else None)
        self.max_results = max_results
        self.timeout_s = timeout_s

    def _search_cached(self, source: EvidenceSource, query: str, lang: str):
        key = f"{source.name}|{lang}|{query}"
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return [Evidence(**e) for e in hit], True
        items = source.search(query, lang, self.max_results)
        if self.cache is not None:
            self.cache.set(key, [e.to_dict() for e in items])
        return items, False

    def _search_one(self, source: EvidenceSource, query: str, fallback: str, lang: str):
        if self.strategy == "v2" and source.name in BOTH_QUERIES_SOURCES and fallback and fallback != query:
            items, cached = self._search_cached(source, query, lang)
            more, cached2 = self._search_cached(source, fallback, lang)
            return deduplicate(items + more), cached and cached2
        items, cached = self._search_cached(source, query, lang)
        if not items and fallback and fallback != query:      # many search APIs AND all terms
            items, cached = self._search_cached(source, fallback, lang)
        return items, cached

    @property
    def translator(self):
        with self._translator_lock:
            if self._translator is None:
                from src.retrieval.translate import ClaimTranslator
                self._translator = ClaimTranslator()
        return self._translator

    def retrieve(self, claim: str, lang: str, query: str | None = None) -> RetrievalResult:
        query = query if query is not None else build_query(claim, lang, version=self.strategy)
        fallback = build_query(claim, lang, max_terms=3, version=self.strategy)
        result = RetrievalResult(query=query, fallback_query=fallback)
        active = [s for s in self.sources if s.supports(lang)]
        for s in self.sources:
            if s not in active:
                result.source_status[s.name] = "skipped"
        if not query or not active:
            return result

        jobs = [(s, s.name, query, fallback, lang) for s in active]
        if self.cross_lingual and lang == "ms":
            try:
                result.translated_claim = self.translator.translate(claim, "ms", "en")
            except Exception as e:                                  # model missing, out of memory ...
                log.warning("translation failed: %s", e)
            if result.translated_claim:
                result.query_en = build_query(result.translated_claim, "en", version=self.strategy)
                fallback_en = build_query(result.translated_claim, "en", max_terms=3, version=self.strategy)
                jobs += [(s, f"{s.name} (en)", result.query_en, fallback_en, "en")
                         for s in self.sources if s.supports("en") and result.query_en]
        elif self.both_ways and lang == "en":
            try:
                result.translated_claim = self.translator.translate(claim, "en", "ms")
            except Exception as e:
                log.warning("translation failed: %s", e)
            if result.translated_claim:
                result.query_ms = build_query(result.translated_claim, "ms", version=self.strategy)
                fallback_ms = build_query(result.translated_claim, "ms", max_terms=3, version=self.strategy)
                jobs += [(s, f"{s.name} (ms)", result.query_ms, fallback_ms, "ms")
                         for s in self.sources if s.supports("ms") and result.query_ms]

        pool = ThreadPoolExecutor(max_workers=len(jobs))
        futures = {pool.submit(self._search_one, s, q, fb, lg): name for s, name, q, fb, lg in jobs}
        done, not_done = wait(futures, timeout=self.timeout_s)
        pool.shutdown(wait=False, cancel_futures=True)

        merged = []
        for fut, name in futures.items():
            if fut in not_done:
                result.source_status[name] = "error: timeout"
                continue
            try:
                items, cached = fut.result()
                merged.extend(items)
                result.source_status[name] = f"{'cached' if cached else 'ok'} ({len(items)})"
            except Exception as e:                                  # network, HTTP, parsing ...
                log.warning("source %s failed: %s", name, e)
                result.source_status[name] = f"error: {type(e).__name__}"
        result.evidence = deduplicate(merged)
        return result


def deduplicate(items: list[Evidence]) -> list[Evidence]:
    seen_urls, seen_titles, out = set(), set(), []
    for e in items:
        title_key = " ".join(e.title.lower().split())
        if (e.url and e.url in seen_urls) or (title_key and title_key in seen_titles):
            continue
        seen_urls.add(e.url)
        if title_key:
            seen_titles.add(title_key)
        out.append(e)
    return out
