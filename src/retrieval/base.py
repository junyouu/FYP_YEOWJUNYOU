"""Common types for evidence retrieval [B]."""
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

import requests

from src.config import HTTP_MAX_RETRIES, HTTP_MIN_INTERVAL_S, HTTP_TIMEOUT_S, HTTP_USER_AGENT


@dataclass
class Evidence:
    source: str              # which retriever found it: wikipedia, google_news, sebenarnya, google_factcheck
    title: str
    snippet: str
    url: str
    domain: str = ""         # publisher domain used for credibility (an aggregator's link may hide it)
    lang: str = ""
    published: str = ""
    rating: str = ""         # fact-check verdict, when the source provides one
    title_is_claim: bool = False   # fact-check titles restate the rumour, so they are not evidence
    claim_reviewed: str = ""       # Google Fact Check: the claim the fact-checkers rated (used by NLI v2)

    def text(self) -> str:
        """Text used for semantic matching and NLI."""
        if self.title_is_claim or not self.title:
            return self.snippet.strip()
        if not self.snippet or self.snippet.strip() == self.title.strip():
            return self.title.strip()
        return f"{self.title.strip()}. {self.snippet.strip()}"

    def to_dict(self) -> dict:
        return asdict(self)


class HttpClient:
    """Thin wrapper so every source shares one User-Agent and timeout, and tests can replace it.

    Polite access: requests to the same host are spaced at least ``min_interval_s`` apart (shared by
    all clients and threads), and a "429 Too Many Requests" / "503" answer is retried after a short
    back-off (the server's Retry-After if it gives one, capped at 10 s).
    """
    _last_request: dict = {}
    _lock = threading.Lock()

    def __init__(self, user_agent: str = HTTP_USER_AGENT, timeout: float = HTTP_TIMEOUT_S, session=None,
                 min_interval_s: float = HTTP_MIN_INTERVAL_S, max_retries: int = HTTP_MAX_RETRIES, sleep=time.sleep):
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self.min_interval_s, self.max_retries, self._sleep = min_interval_s, max_retries, sleep

    def _wait_turn(self, host: str) -> None:
        with HttpClient._lock:                      # reserve the next slot for this host
            now = time.monotonic()
            slot = max(now, HttpClient._last_request.get(host, 0.0) + self.min_interval_s)
            HttpClient._last_request[host] = slot
        if slot > now:
            self._sleep(slot - now)

    def get(self, url: str, params: dict | None = None):
        return self._request("get", url, params=params)

    def post(self, url: str, data: dict | None = None, headers: dict | None = None):
        return self._request("post", url, data=data, headers=headers)

    def _request(self, method: str, url: str, **kw):
        host = urlsplit(url).netloc
        for attempt in range(self.max_retries + 1):
            self._wait_turn(host)
            r = getattr(self.session, method)(url, timeout=self.timeout, **kw)
            if r.status_code not in (429, 503) or attempt == self.max_retries:
                break
            retry_after = r.headers.get("Retry-After", "") if hasattr(r, "headers") else ""
            self._sleep(min(float(retry_after) if retry_after.isdigit() else 2.0 * (attempt + 1), 10.0))
        r.raise_for_status()
        return r

    def get_json(self, url: str, params: dict | None = None):
        return self.get(url, params).json()

    def get_bytes(self, url: str, params: dict | None = None) -> bytes:
        return self.get(url, params).content


class EvidenceSource(ABC):
    name: str = "source"
    languages: tuple = ("en", "ms")

    def __init__(self, http: HttpClient | None = None):
        self.http = http or HttpClient()

    @property
    def enabled(self) -> bool:
        return True

    def supports(self, lang: str) -> bool:
        return self.enabled and lang in self.languages

    @abstractmethod
    def search(self, query: str, lang: str, max_results: int = 5) -> list[Evidence]:
        ...
