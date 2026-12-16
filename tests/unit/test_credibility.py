"""Unit tests: source credibility [E] (src/credibility/*)."""
import pytest

from src.credibility.domains import host_and_path, hostname, registered_domain
from src.credibility.scorer import CredibilityScorer


@pytest.mark.parametrize("url, expected", [
    ("https://www.thestar.com.my/news/nation/x", "thestar.com.my"),
    ("http://news.bbc.co.uk/1/hi", "bbc.co.uk"),
    ("en.wikipedia.org", "wikipedia.org"),
    ("HTTPS://WWW.Reuters.com/world", "reuters.com"),
    ("", ""),
])
def test_registered_domain(url, expected):
    """Domain extraction from URLs (www, .com.my, .co.uk, sub-domains, upper case, empty). Expected: the registered domain."""
    assert registered_domain(url) == expected


def test_hostname_and_path_helpers():
    """Hostname and host+path helpers. Expected: 'example.com' and 'medium.com/some-blog/post'."""
    assert hostname("https://www.Example.com/a/b") == "example.com"
    assert host_and_path("https://medium.com/some-blog/post/") == "medium.com/some-blog/post"


@pytest.fixture(scope="module")
def scorer():
    return CredibilityScorer()


def test_iffy_listed_domain_gets_low_score_with_reason(scorer):
    """An Iffy News-listed site. Expected: low_credibility, score <= 0.4, reason mentions Iffy News and MBFC."""
    r = scorer.score("https://www.100percentfedup.com/story")
    assert r.category == "low_credibility" and r.score <= 0.4
    assert "Iffy News" in r.reason and "MBFC" in r.reason


@pytest.mark.parametrize("url, category, minimum", [
    ("https://www.reuters.com/world/x", "trusted", 0.9),
    ("https://www.bernama.com/bm/news.php", "trusted", 0.9),
    ("https://sebenarnya.my/ron95", "fact_checker", 1.0),
    ("https://factcheck.afp.com/x", "fact_checker", 1.0),     # sub-domain entry wins over afp.com
    ("https://www.moh.gov.my/index.php", "government", 0.9),
    ("https://www.um.edu.my/research", "academic", 0.8),
])
def test_trusted_categories(scorer, url, category, minimum):
    """Reuters, Bernama, sebenarnya.my, factcheck.afp.com, a .gov.my and a .edu.my site. Expected: the right category and a high score."""
    r = scorer.score(url)
    assert r.category == category and r.score >= minimum


def test_unknown_domain_is_neutral(scorer):
    """A domain in no list. Expected: category 'unknown', score 0.5."""
    r = scorer.score("https://some-random-blog.net/post")
    assert (r.category, r.score) == ("unknown", 0.5)


def test_missing_domain(scorer):
    """Empty URL. Expected: 'unknown' (no crash)."""
    assert scorer.score("").category == "unknown"


def test_scores_are_probabilities(scorer):
    """Several domains. Expected: every score in [0, 1]."""
    for u in ["reuters.com", "100percentfedup.com", "x.gov", "abc.xyz"]:
        assert 0 <= scorer.score(u).score <= 1


def test_custom_tables_and_path_level_blocklist(tmp_path):
    """Custom lists with a path-level entry (medium.com/bad-blog). Expected: sub-domain of a listed site blocked, only that blog path blocked, custom unknown score used."""
    iffy = tmp_path / "iffy.csv"
    iffy.write_text("Domain,MBFC Fact,MBFC Bias,Score,Lang,URL\n"
                    "badsite.com,VL,CP,0.0,en,https://badsite.com\n"
                    "medium.com/bad-blog,L,FN,0.1,en,https://medium.com/bad-blog\n", encoding="utf-8")
    trusted = tmp_path / "trusted.csv"
    trusted.write_text("domain,score,category,reason\ngood.org,0.9,trusted,Good\n", encoding="utf-8")
    s = CredibilityScorer(iffy, trusted, unknown_score=0.4)
    assert s.score("https://news.badsite.com/a").score == 0.0
    assert s.score("https://medium.com/bad-blog/post-1").category == "low_credibility"
    assert s.score("https://medium.com/good-blog/post").category == "unknown"   # rest of medium.com untouched
    assert s.score("good.org").score == 0.9
    assert s.score("other.org").score == 0.4
