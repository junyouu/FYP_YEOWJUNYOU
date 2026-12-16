"""Unit tests: full-text fetch for close credible matches (src/retrieval/fulltext.py), experiment 2026-12-12.
No network: HTTP answers are faked. To remove with the experiment: delete this file."""
import json

import numpy as np

from src.matching.semantic import MatchedEvidence, SemanticMatcher
from src.retrieval.base import Evidence
from scripts.evaluation.fulltext_dev import expand_matches, windows   # moved there 2026-12-14
from src.retrieval.fulltext import FullTextFetcher, Page, extract, is_google_news

BODY = ("Nearly two-thirds of US imports from Malaysia could qualify for tariff exemptions. "
        "Over 65% of US imports from Malaysia matched the proposed exemption list. "
        "The share was 49.7% a year earlier, PublicInvest said.")
HTML = f"""<html><head><meta property="og:description" content="Two-thirds of Malaysia's US exports could escape tariffs, says PublicInvest.">
<script type="application/ld+json">{json.dumps({"@type": "NewsArticle", "articleBody": BODY + " " + "Filler words here. " * 10})}</script>
</head><body><nav><p>Subscribe to our newsletter for the latest news today</p></nav></body></html>"""


class Resp:
    def __init__(self, text, url=""):
        self.text, self.url = text, url


class FakeHttp:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def get(self, url, params=None):
        self.calls.append(("GET", url))
        if url not in self.pages:
            raise ConnectionError("blocked")
        return Resp(self.pages[url], url)

    def post(self, url, data=None, headers=None):
        self.calls.append(("POST", url))
        req = json.loads(data["f.req"])[0][0][1]
        assert json.loads(req)[2] == "ABC"                 # the article id from the link
        return Resp(')]}\'\n\n[["wrb.fr","Fbv4je","[\\"garturlres\\",\\"https://www.theedgemalaysia.com/node/1\\",1]",null]]')


def test_extract_prefers_meta_description_and_json_ld_body():
    """An article page with og:description, a schema.org articleBody and a navigation paragraph.
    Expected: the description, the body split into sentences, and no navigation text."""
    p = extract(HTML, "https://x")
    assert p.description.startswith("Two-thirds of Malaysia's US exports")
    assert p.sentences[1] == "Over 65% of US imports from Malaysia matched the proposed exemption list."
    assert not any("newsletter" in s for s in p.sentences)


def test_extract_falls_back_to_paragraphs():
    """No JSON-LD: paragraphs of at least 8 words inside <article>. Expected: short paragraphs are dropped."""
    html = ("<html><body><article><p>Share this</p><p>The ministry said the new rules start on Monday "
            "across all states. Officials will brief the press.</p></article></body></html>")
    assert extract(html).sentences == ["The ministry said the new rules start on Monday across all states.",
                                       "Officials will brief the press."]


def test_windows_start_with_description_then_two_sentence_windows():
    """Page with a description and 3 sentences. Expected: description, then 2 overlapping 2-sentence windows."""
    w = windows(Page("u", "A description of at least six words.", ["One two three four.", "Five six seven eight.",
                                                                    "Nine ten eleven twelve."]))
    assert w == [("description", "A description of at least six words."),
                 ("body", "One two three four. Five six seven eight."),
                 ("body", "Five six seven eight. Nine ten eleven twelve.")]


def test_google_news_link_is_resolved_then_fetched_and_cached(tmp_path):
    """A Google News link: its page gives a signature and timestamp, batchexecute gives the publisher URL.
    Expected: the publisher page is read; a second fetch comes from the cache with no new requests."""
    gn = "https://news.google.com/rss/articles/ABC?oc=5"
    http = FakeHttp({"https://news.google.com/rss/articles/ABC": '<c-wiz data-n-a-sg="SIG" data-n-a-ts="1700000000">',
                     "https://www.theedgemalaysia.com/node/1": HTML})
    f = FullTextFetcher(http=http, cache_path=tmp_path / "c.json")
    assert is_google_news(gn)
    p = f.fetch(gn)
    assert p.url == "https://www.theedgemalaysia.com/node/1" and p.sentences and not p.error
    n = len(http.calls)
    assert FullTextFetcher(http=http, cache_path=tmp_path / "c.json").fetch(gn).sentences == p.sentences
    assert len(http.calls) == n


def test_blocked_page_gives_an_error_not_an_exception(tmp_path):
    """The publisher refuses the request. Expected: a Page with error set and no text."""
    p = FullTextFetcher(http=FakeHttp({}), cache_path=tmp_path / "c.json").fetch("https://example.com/a")
    assert p.error and not p.sentences and not p.description


def bag_encoder(texts):
    vocab = sorted({w for t in texts for w in t.lower().replace(".", "").split()})
    return np.array([[t.lower().replace(".", "").split().count(w) for w in vocab] for t in texts], dtype=float)


class StubFetcher:
    def __init__(self):
        self.urls = []

    def fetch(self, url):
        self.urls.append(url)
        return extract(HTML, "https://www.theedgemalaysia.com/node/1")


def test_expand_fetches_only_close_credible_matches():
    """Three matches: close + credible, close + not credible, credible + not close.
    Expected: only the first page is fetched; its windows closest to the claim come back, at most `windows`."""
    claim = "Over 65% of US imports from Malaysia matched the proposed exemption list"
    ms = [MatchedEvidence(Evidence("google_news", "t1", "", "https://a", "theedgemalaysia.com"), "t1", 0.9),
          MatchedEvidence(Evidence("google_news", "t2", "", "https://b", "blog.example"), "t2", 0.9),
          MatchedEvidence(Evidence("google_news", "t3", "", "https://c", "thestar.com.my"), "t3", 0.4)]
    cred = {"https://a": 0.85, "https://b": 0.5, "https://c": 0.85}
    f = StubFetcher()
    extras, (tried, read) = expand_matches([(claim, ms)], f, SemanticMatcher(encoder=bag_encoder),
                                           lambda ev: cred[ev.url], 0.7, 0.8, 2)
    assert f.urls == ["https://a"] and (tried, read) == (1, 1)
    assert len(extras[0]) == 2 and all(x.parent == 0 for x in extras[0])
    assert "65%" in extras[0][0].match.passage
