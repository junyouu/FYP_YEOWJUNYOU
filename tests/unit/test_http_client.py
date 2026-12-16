"""Unit tests: polite HTTP access (src/retrieval/base.py HttpClient). No network: a fake session is used."""
import pytest
import requests

from src.retrieval.base import HttpClient


class FakeResp:
    def __init__(self, status=200, headers=None):
        self.status_code, self.headers = status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return {"ok": True}


class FakeSession:
    def __init__(self, statuses):
        self.statuses, self.headers, self.calls = list(statuses), {}, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        status = self.statuses.pop(0) if self.statuses else 200
        return FakeResp(*status) if isinstance(status, tuple) else FakeResp(status)


@pytest.fixture(autouse=True)
def fresh_throttle():
    HttpClient._last_request.clear()
    yield
    HttpClient._last_request.clear()


def make(statuses, interval=1.0, retries=2):
    sleeps = []
    client = HttpClient(session=FakeSession(statuses), min_interval_s=interval, max_retries=retries,
                        sleep=sleeps.append)
    return client, sleeps


def test_user_agent_is_generic_and_set():
    """Client headers. Expected: the project's generic User-Agent (no personal details) is sent."""
    client, _ = make([200])
    ua = client.session.headers["User-Agent"]
    assert ua.startswith("FYP-Misinformation-Checker") and "@" not in ua


def test_requests_to_same_host_are_spaced():
    """Two quick requests to the same host with a 1 s minimum interval.
    Expected: the second request waits (a sleep close to 1 s is requested)."""
    client, sleeps = make([200, 200])
    client.get_json("https://news.google.com/rss/a")
    client.get_json("https://news.google.com/rss/b")
    assert len(sleeps) == 1 and 0.9 < sleeps[0] <= 1.0


def test_different_hosts_are_not_delayed():
    """Requests to two different hosts. Expected: no waiting between them."""
    client, sleeps = make([200, 200])
    client.get_json("https://en.wikipedia.org/w/api.php")
    client.get_json("https://news.google.com/rss/a")
    assert sleeps == []


def test_429_is_retried_then_succeeds():
    """Server answers 429 once, then 200. Expected: one retry after a back-off, and the JSON is returned."""
    client, sleeps = make([429, 200], interval=0)
    assert client.get_json("https://news.google.com/rss/a") == {"ok": True}
    assert len(client.session.calls) == 2 and sleeps == [2.0]


def test_retry_after_header_is_respected_but_capped():
    """429 with Retry-After: 3, then 429 with Retry-After: 60, then 200.
    Expected: waits of 3 s and 10 s (capped), then success."""
    client, sleeps = make([(429, {"Retry-After": "3"}), (429, {"Retry-After": "60"}), 200], interval=0)
    client.get_json("https://news.google.com/rss/a")
    assert sleeps == [3.0, 10.0]


def test_gives_up_after_max_retries():
    """Server keeps answering 429. Expected: 1 request + 2 retries, then an HTTPError (the source is
    reported as failed and the other sources still answer)."""
    client, _ = make([429, 429, 429, 429], interval=0)
    with pytest.raises(requests.HTTPError):
        client.get_json("https://news.google.com/rss/a")
    assert len(client.session.calls) == 3


def test_other_errors_are_not_retried():
    """Server answers 404. Expected: no retry, HTTPError raised immediately."""
    client, _ = make([404], interval=0)
    with pytest.raises(requests.HTTPError):
        client.get_bytes("https://sebenarnya.my/wp-json/x")
    assert len(client.session.calls) == 1
