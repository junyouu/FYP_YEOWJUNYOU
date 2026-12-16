"""Article pages behind evidence links, for the figure check of the final system (src/nli/figures.py check()).

Google News gives only a headline. FullTextFetcher fetches the article page and returns its meta description and
body sentences, so the figure check can compare the article's sentences with the source's. (It was written for the
removed full-text experiments, 2026-12-12; their passage windows and expand_matches() now live in
scripts/evaluation/fulltext_dev.py, which produced the final system's saved clause-NLI data.)

Google News links (news.google.com/rss/articles/...) do not contain the publisher's URL. They are resolved with
the two requests the Google News web page itself makes (the article page gives a signature and timestamp, then
the "batchexecute" endpoint returns the URL). This is an undocumented Google endpoint, used with the user's
approval (2026-12-12); it may stop working without notice, in which case the headline is used as before.

Extractor "v2" (2026-12-14, used by the figure check of the final system; "v1" is unchanged and still the default):
also reads the article body that NSTP sites (NST, Berita Harian, Harian Metro) embed as JSON in an
<article-component :article="..."> attribute, unescapes HTML entities left in the text (Sinar Harian), splits
sentences glued together without a space ("Ahad.Suruhanjaya"), and records the schema.org "provider" of pages that
republish another outlet's article (Yahoo News: provider = Malay Mail). v2 pages are cached under "v2|<url>", so the
v1 cache entries are untouched.

Every page is cached (data/cache/fulltext_cache.json) so evaluations are repeatable. All requests go through
HttpClient: one User-Agent, a timeout, and at least HTTP_MIN_INTERVAL_S between requests to the same host.
"""
import html as htmllib
import json
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from src.config import FULLTEXT_CACHE
from src.retrieval.base import HttpClient
from src.retrieval.cache import JsonCache

GN_HOST = "news.google.com"
GN_BATCH = "https://news.google.com/_/DotsSplashUi/data/batchexecute"
MAX_BODY_CHARS = 20000
MIN_PARAGRAPH_WORDS = 8
SENTENCE_END = re.compile(r"(?<=[.!?])[\"'”’)]?\s+(?=[A-Z0-9\"'“‘(\[])")
GLUED = re.compile(r"(?<=[a-z]{2}[.!?])(?=[A-Z\"“‘])|(?<=[a-z]{2}[.!?][\"”’])(?=[A-Z\"“‘])")   # "Ahad.Suruhanjaya"
AGGREGATORS = ("yahoo.com", "msn.com")      # republish other outlets' articles and name them as schema.org provider


@dataclass
class Page:
    url: str                                   # the publisher's URL (resolved)
    description: str = ""                      # og:description / meta description
    sentences: list = field(default_factory=list)
    error: str = ""
    provider_url: str = ""                     # v2: the original outlet of a republished article (schema.org provider)

    def to_dict(self):
        return {"url": self.url, "description": self.description, "sentences": self.sentences, "error": self.error,
                "provider_url": self.provider_url}


def is_google_news(url: str) -> bool:
    return urlsplit(url).netloc == GN_HOST and "/articles/" in url


def _meta(soup, *keys) -> str:
    for k in keys:
        tag = soup.find("meta", attrs={"property": k}) or soup.find("meta", attrs={"name": k})
        if tag and tag.get("content", "").strip():
            return re.sub(r"\s+", " ", tag["content"]).strip()
    return ""


def _article_body_from_json_ld(soup) -> str:
    """Many news sites embed the whole text as schema.org articleBody."""
    def find(o):
        if isinstance(o, dict):
            if isinstance(o.get("articleBody"), str) and len(o["articleBody"].split()) > 30:
                return o["articleBody"]
            for v in o.values():
                r = find(v)
                if r:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = find(v)
                if r:
                    return r
        return ""
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            body = find(json.loads(tag.string or ""))
        except (json.JSONDecodeError, TypeError):
            continue
        if body:
            return body
    return ""


def _json_ld(soup) -> list:
    out = []
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            d = json.loads(tag.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        out.extend(d if isinstance(d, list) else [d])
    return [d for d in out if isinstance(d, dict)]


def _provider_url(soup, url: str) -> str:
    """For an aggregator's page (AGGREGATORS), the URL of the outlet it republishes (schema.org provider)."""
    host = urlsplit(url).netloc.lower()
    if not any(host == a or host.endswith("." + a) for a in AGGREGATORS):
        return ""
    for d in _json_ld(soup):
        prov = d.get("provider") or d.get("sourceOrganization")
        prov = prov[0] if isinstance(prov, list) and prov else prov
        if isinstance(prov, dict) and isinstance(prov.get("url"), str) and prov["url"].startswith("http"):
            if urlsplit(prov["url"]).netloc.lower() != host:
                return prov["url"]
    return ""


def _nstp_body(soup) -> str:
    """NSTP sites embed the article as JSON in <article-component :article="{...}"> ("body" is HTML)."""
    from bs4 import BeautifulSoup
    for tag in soup.find_all(attrs={":article": True}):
        try:
            body = json.loads(tag[":article"]).get("body") or ""
        except (json.JSONDecodeError, TypeError, AttributeError):
            continue
        paras = [p.get_text(" ") for p in BeautifulSoup(body, "lxml").find_all("p")]
        text = " ".join(re.sub(r"\s+", " ", p).strip() for p in paras if p.strip())
        if len(text.split()) > 30:
            return text
    return ""


def _sentences_v2(body: str) -> list[str]:
    out = []
    for s in SENTENCE_END.split(body):
        out.extend(x.strip() for x in GLUED.split(s))
    return [s for s in out if len(s.split()) >= 4]


def extract(html: str, url: str = "", version: str = "v1") -> Page:
    """Meta description and body sentences of an article page (version "v2": see the module docstring)."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    desc = _meta(soup, "og:description", "description", "twitter:description")
    if version == "v2":
        provider = _provider_url(soup, url)
        body = _article_body_from_json_ld(soup) or _nstp_body(soup)
        if not body:
            for t in soup(["script", "style", "nav", "header", "footer", "aside", "form", "figure"]):
                t.decompose()
            root = soup.find("article") or soup.body or soup
            paras = [re.sub(r"\s+", " ", p.get_text(" ")).strip() for p in root.find_all("p")]
            body = " ".join(p for p in paras if len(p.split()) >= MIN_PARAGRAPH_WORDS)
        for _ in range(2):                                     # "&amp;ldquo;" -> "&ldquo;" -> "“"
            body, desc = htmllib.unescape(body), htmllib.unescape(desc)
        body = re.sub(r"\s+", " ", body).strip()[:MAX_BODY_CHARS]
        return Page(url=url, description=desc, sentences=_sentences_v2(body) if body else [], provider_url=provider)
    body = _article_body_from_json_ld(soup)
    if not body:
        for t in soup(["script", "style", "nav", "header", "footer", "aside", "form", "figure"]):
            t.decompose()
        root = soup.find("article") or soup.body or soup
        paras = [re.sub(r"\s+", " ", p.get_text(" ")).strip() for p in root.find_all("p")]
        body = " ".join(p for p in paras if len(p.split()) >= MIN_PARAGRAPH_WORDS)
    body = re.sub(r"\s+", " ", body).strip()[:MAX_BODY_CHARS]
    sentences = [s.strip() for s in SENTENCE_END.split(body) if len(s.split()) >= 4] if body else []
    return Page(url=url, description=desc, sentences=sentences)


class FullTextFetcher:
    def __init__(self, http: HttpClient | None = None, use_cache: bool = True, cache_path=FULLTEXT_CACHE,
                 extractor: str = "v1"):
        self.http = http or HttpClient()
        self.cache = JsonCache(cache_path, ttl_hours=24 * 365) if use_cache else None
        self.extractor = extractor
        self._key = (lambda u: u) if extractor == "v1" else (lambda u: f"{extractor}|{u}")

    def resolve(self, url: str) -> str:
        """Publisher URL of a Google News link (other URLs are returned unchanged)."""
        if not is_google_news(url):
            return url
        art_id = url.split("/articles/")[1].split("?")[0]
        page = self.http.get(f"https://{GN_HOST}/rss/articles/{art_id}").text
        sg = re.search(r'data-n-a-sg="([^"]+)"', page)
        ts = re.search(r'data-n-a-ts="([^"]+)"', page)
        if not (sg and ts):
            raise ValueError("Google News page without a link signature")
        inner = ["garturlreq", [["X", "X", ["X", "X"], None, None, 1, 1, "US:en", None, 1, None, None, None, None,
                                 None, 0, 1], "X", "X", 1, [1, 1, 1], 1, 1, None, 0, 0, None, 0],
                 art_id, int(ts.group(1)), sg.group(1)]
        req = [[["Fbv4je", json.dumps(inner), None, "generic"]]]
        r = self.http.post(GN_BATCH, data={"f.req": json.dumps(req)},
                           headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"})
        m = re.search(r'garturlres\\",\\"(https?://[^"\\]+)', r.text)
        if not m:
            raise ValueError("Google News did not return a publisher URL")
        return m.group(1)

    def fetch(self, url: str) -> Page:
        """The article behind url (cached). Failures return a Page with error set and no text."""
        if self.cache is not None:
            hit = self.cache.get(self._key(url))
            if hit is not None:
                return Page(**hit)
        try:
            real = self.resolve(url)
            r = self.http.get(real)
            page = extract(r.text, getattr(r, "url", real) or real, self.extractor)
        except Exception as e:            # network, paywall, blocked, parse: fall back to the headline
            page = Page(url=url, error=f"{type(e).__name__}: {str(e)[:120]}")
        if self.cache is not None:
            self.cache.set(self._key(url), page.to_dict())
        return page
