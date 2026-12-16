"""Evidence sources. Each returns a list of Evidence for a keyword query in one language.

| Source            | Gives                                   | Key needed |
|-------------------|-----------------------------------------|------------|
| Wikipedia (en/ms) | encyclopedic background facts           | no         |
| Google News RSS   | recent news headlines + publisher       | no         |
| Sebenarnya.my     | Malaysian government fact-checks (ms)   | no         |
| Google Fact Check | ClaimReview verdicts from fact-checkers | yes (env GOOGLE_FACTCHECK_API_KEY) |
"""
import html
import os
import re
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup

from src.credibility.domains import hostname
from src.retrieval.base import Evidence, EvidenceSource


def strip_html(s: str) -> str:
    text = BeautifulSoup(html.unescape(s or ""), "html.parser").get_text(" ")
    return re.sub(r"\s+", " ", text).strip()


class WikipediaSource(EvidenceSource):
    name = "wikipedia"
    languages = ("en", "ms")
    API = "https://{lang}.wikipedia.org/w/api.php"

    def search(self, query, lang, max_results=5):
        if not query:
            return []
        data = self.http.get_json(self.API.format(lang=lang), params={
            "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
            "generator": "search", "gsrsearch": query, "gsrlimit": max_results,
            "prop": "extracts|info", "exintro": 1, "explaintext": 1, "exchars": 1200, "inprop": "url",
        })
        pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
        return [Evidence(source=self.name, title=p.get("title", ""), snippet=(p.get("extract") or "").strip(),
                         url=p.get("fullurl", ""), domain="wikipedia.org", lang=lang)
                for p in pages if p.get("extract")]


class GoogleNewsSource(EvidenceSource):
    """Google News RSS search, Malaysian edition. Headlines only (no article body)."""
    name = "google_news"
    languages = ("en", "ms")
    URL = "https://news.google.com/rss/search"
    EDITION = {"en": {"hl": "en-MY", "gl": "MY", "ceid": "MY:en"},
               "ms": {"hl": "ms", "gl": "MY", "ceid": "MY:ms"}}

    def search(self, query, lang, max_results=5):
        if not query:
            return []
        root = ET.fromstring(self.http.get_bytes(self.URL, params={"q": query, **self.EDITION[lang]}))
        out = []
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            src = item.find("source")
            publisher = (src.text or "").strip() if src is not None else ""
            pub_url = src.get("url", "") if src is not None else ""
            if publisher and title.endswith(" - " + publisher):
                title = title[: -len(" - " + publisher)].strip()
            out.append(Evidence(source=self.name, title=title, snippet="", url=(item.findtext("link") or "").strip(),
                                domain=hostname(pub_url), lang=lang,
                                published=(item.findtext("pubDate") or "").strip()))
            if len(out) >= max_results:
                break
        return out


class SebenarnyaSource(EvidenceSource):
    """sebenarnya.my (MCMC) through its public WordPress REST API.

    Post titles restate the rumour being checked, so only the excerpt (the official
    explanation) is used as evidence text.
    """
    name = "sebenarnya"
    languages = ("ms",)
    URL = "https://sebenarnya.my/wp-json/wp/v2/posts"

    def search(self, query, lang, max_results=5):
        if not query:
            return []
        posts = self.http.get_json(self.URL, params={"search": query, "per_page": max_results,
                                                     "_fields": "title,link,date,excerpt"})
        out = []
        for p in posts:
            excerpt = strip_html(p.get("excerpt", {}).get("rendered", ""))
            excerpt = re.sub(r"\s*(\[…\]|\[\.\.\.\]|Read More.*)$", "", excerpt).strip()
            if excerpt:
                out.append(Evidence(source=self.name, title=strip_html(p.get("title", {}).get("rendered", "")),
                                    snippet=excerpt, url=p.get("link", ""), domain="sebenarnya.my", lang="ms",
                                    published=p.get("date", ""), title_is_claim=True))
        return out


FALSE_RATINGS = ("false", "fake", "pants on fire", "incorrect", "misleading", "mostly false", "hoax",
                 "palsu", "tidak benar", "salah", "scam")
TRUE_RATINGS = ("true", "correct", "accurate", "mostly true", "benar", "tulen")


# NLI v2 reads ratings more carefully than rating_sentence() (v1, unchanged):
# - negated forms are read first: "Tak Benar" (Malay "not true") contains "benar" (true), and v1 turns it into
#   "Adalah benar bahawa ..." ("It is true that ..."); long ratings ("This is not true. ...") contain "true";
# - mixed ratings ("Partly true", "Mixture", "Half true") and unclear ones give 0 (no direction).
NEGATED_RATINGS = ("not true", "untrue", "isn't true", "not correct", "no evidence", "unfounded", "baseless",
                   "unproven", "no proof", "tidak benar", "tak benar", "bukan benar", "tidak tepat", "wrong",
                   "not the case", "isn't the case", "pinocchio", "unsupported")
MIXED_RATINGS = ("partly", "partially", "half", "mixture", "mixed", "missing context", "needs context", "satire")


def rating_sign(rating: str) -> int:
    """-1 for a false-type ClaimReview rating, +1 for a true-type rating, 0 for mixed or unclear ratings."""
    r = (rating or "").lower()
    if any(k in r for k in MIXED_RATINGS):
        return 0
    if any(k in r for k in NEGATED_RATINGS) or any(k in r for k in FALSE_RATINGS):
        return -1
    if any(k in r for k in TRUE_RATINGS):
        return 1
    return 0


def rating_sentence(claim_text: str, rating: str, lang: str) -> str:
    """Turn a ClaimReview rating into a sentence an NLI model can read."""
    r = (rating or "").lower()
    if any(k in r for k in FALSE_RATINGS):
        return (f"Tidak benar bahawa {claim_text}" if lang == "ms" else f"It is false that {claim_text}")
    if any(k in r for k in TRUE_RATINGS):
        return (f"Adalah benar bahawa {claim_text}" if lang == "ms" else f"It is true that {claim_text}")
    return f"Fact-checkers rated the claim '{claim_text}' as: {rating}"


def careful_rating_sentence(claim_text: str, rating: str, lang: str) -> str:
    """v2: the same sentences as rating_sentence(), but the direction comes from rating_sign(), so negated
    ratings ('Tak Benar', 'This is not true ...') are no longer turned into 'It is true that ...'."""
    sign = rating_sign(rating)
    if sign < 0:
        return f"Tidak benar bahawa {claim_text}" if lang == "ms" else f"It is false that {claim_text}"
    if sign > 0:
        return f"Adalah benar bahawa {claim_text}" if lang == "ms" else f"It is true that {claim_text}"
    return f"Fact-checkers rated the claim '{claim_text}' as: {rating}"


class GoogleFactCheckSource(EvidenceSource):
    name = "google_factcheck"
    languages = ("en", "ms")
    URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    def __init__(self, http=None, api_key: str | None = None, any_language_for: tuple = (), careful_ratings: bool = False):
        """any_language_for (retrieval v2): languages searched WITHOUT a language filter. Few fact-checks are
        written in Malay; Malaysian hoaxes are often checked in English (AFP, Reuters) and the multilingual
        matcher and NLI can use them."""
        super().__init__(http)
        self.api_key = api_key if api_key is not None else os.environ.get("GOOGLE_FACTCHECK_API_KEY", "")
        self.any_language_for = tuple(any_language_for)
        self.careful_ratings = careful_ratings      # v2: rating sentence from rating_sign() ('Tak Benar' = false)

    @property
    def enabled(self):
        return bool(self.api_key)

    def search(self, query, lang, max_results=5):
        if not query or not self.enabled:
            return []
        params = {"query": query, "pageSize": max_results, "key": self.api_key}
        if lang not in self.any_language_for:
            params["languageCode"] = lang
        data = self.http.get_json(self.URL, params=params)
        out = []
        for c in data.get("claims", []):
            for review in c.get("claimReview", [])[:1]:
                rating = review.get("textualRating", "")
                # unfiltered search (v2): the review may be in another language; keep its own language
                ev_lang = (review.get("languageCode") or lang) if lang in self.any_language_for else lang
                sentence_lang = ev_lang if ev_lang in ("en", "ms") else "en"
                snippet = (careful_rating_sentence(c.get("text", ""), rating, sentence_lang) if self.careful_ratings
                           else rating_sentence(c.get("text", ""), rating, sentence_lang))
                out.append(Evidence(source=self.name, title=review.get("title") or c.get("text", ""),
                                    snippet=snippet,
                                    url=review.get("url", ""),
                                    domain=hostname(review.get("publisher", {}).get("site", "")
                                                    or review.get("url", "")),
                                    lang=ev_lang, published=review.get("reviewDate", ""), rating=rating,
                                    title_is_claim=True, claim_reviewed=c.get("text", "")))
        return out[:max_results]


def default_sources(http=None, version: str = "v1") -> list[EvidenceSource]:
    """The four sources. v2 reads fact-check ratings with rating_sign(). Searching Google Fact Check in every language for
    Malay claims (any_language_for=("ms",)) was tried for v2 and found no relevant passage on the dev articles,
    so v2 searches the English sources with a translated claim instead (retriever.py)."""
    factcheck = GoogleFactCheckSource(http, careful_ratings=version == "v2")
    return [WikipediaSource(http), GoogleNewsSource(http), SebenarnyaSource(http), factcheck]
