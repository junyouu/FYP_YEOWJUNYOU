"""Shared fixtures and stubs.

Unit tests replace the heavy parts (sentence-transformer, XLM-R NLI, HTTP) with small,
deterministic stubs so each component's own logic is tested in isolation and quickly.
Integration tests (tests/integration) use the real models.
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from src.retrieval.base import Evidence, EvidenceSource  # noqa: E402


# ------------------------------------------------------------------ stub models
def bag_of_words_encoder(texts, dim=256):
    """Deterministic stand-in for a sentence encoder: hashed bag of lower-cased words."""
    out = np.zeros((len(texts), dim))
    for i, t in enumerate(texts):
        for w in str(t).lower().split():
            w = w.strip(".,!?\"'()")
            if w:
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    return out


def keyword_nli(premises, hypotheses):
    """Stand-in NLI: premise containing 'not'/'false'/'tidak' -> contradiction, sharing words -> entailment."""
    rows = []
    for p, h in zip(premises, hypotheses):
        pw, hw = set(p.lower().split()), set(h.lower().split())
        if pw & {"not", "false", "tidak", "palsu", "never"}:
            rows.append([0.05, 0.05, 0.90])
        elif len(pw & hw) >= 2:
            rows.append([0.90, 0.05, 0.05])
        else:
            rows.append([0.10, 0.80, 0.10])
    return np.array(rows)


@pytest.fixture
def stub_encoder():
    return bag_of_words_encoder


@pytest.fixture
def stub_nli():
    return keyword_nli


# ------------------------------------------------------------------ stub sources
class StaticSource(EvidenceSource):
    """Returns fixed evidence, optionally failing or only for some languages."""

    def __init__(self, name, items=(), languages=("en", "ms"), error=None, enabled=True, delay=0.0):
        self.name, self.items, self.languages = name, list(items), tuple(languages)
        self.error, self._enabled, self.delay, self.calls = error, enabled, delay, []

    @property
    def enabled(self):
        return self._enabled

    def search(self, query, lang, max_results=5):
        import time
        self.calls.append((query, lang))
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return [e for e in self.items if not e.lang or e.lang == lang][:max_results]


@pytest.fixture
def make_evidence():
    def _make(title="", snippet="", url="https://example.com/a", domain="example.com", source="test", lang="en",
              **kw):
        return Evidence(source=source, title=title, snippet=snippet, url=url, domain=domain, lang=lang, **kw)
    return _make


@pytest.fixture
def static_source():
    return StaticSource


# ------------------------------------------------------------------ fake HTTP
class FakeResponse:
    def __init__(self, payload=None, content=b"", status=200):
        self._payload, self.content, self.status_code = payload, content, status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeHttp:
    """Records requests and returns canned responses: {url_substring: payload or bytes}."""

    def __init__(self, routes):
        self.routes, self.requests = routes, []

    def _match(self, url):
        for key, value in self.routes.items():
            if key in url:
                return value
        raise AssertionError(f"unexpected URL {url}")

    def get_json(self, url, params=None):
        self.requests.append((url, params))
        return self._match(url)

    def get_bytes(self, url, params=None):
        self.requests.append((url, params))
        return self._match(url)


@pytest.fixture
def fake_http():
    return FakeHttp


@pytest.fixture(scope="session")
def root():
    return ROOT


# ------------------------------------------------------------------ per-test details for the test report
# Active only when FYP_TEST_DETAILS is set (report_generator/run_tests.py sets it). Every passing assert is
# recorded with its evaluated values (pytest's assertion-pass hook), so the report can show the actual result
# of each test case next to the expected result written in the test's docstring.
import json as _json  # noqa: E402

_DETAILS_FILE = ROOT / "reports" / "tests" / "test_cases.json"
_details = {}


def _detail(item):
    return _details.setdefault(item.nodeid, {
        "nodeid": item.nodeid, "suite": "integration" if "integration" in item.nodeid else "unit",
        "file": Path(str(item.fspath)).name, "test": item.originalname or item.name,
        "params": item.callspec.id if hasattr(item, "callspec") else "",
        "doc": (item.function.__doc__ or "").strip() if hasattr(item, "function") else "",
        "markers": sorted({m.name for m in item.iter_markers()} & {"slow", "network"}),
        "assertions": [], "outcome": None, "duration_s": 0.0, "message": ""})


def pytest_assertion_pass(item, lineno, orig, expl):
    if os.environ.get("FYP_TEST_DETAILS"):
        raw = [ln.strip() for ln in str(expl).splitlines() if ln.strip()]
        # first line = the comparison with evaluated values; keep up to two "where ..." lines that say what
        # each value is. pytest.approx adds "comparison failed" text even when the assert passed: dropped.
        lines = raw[:1] + [ln for ln in raw[1:] if "where" in ln][:2]
        _detail(item)["assertions"].append({"line": lineno, "assert": orig, "evaluated": " | ".join(lines)[:400]})


def pytest_runtest_makereport(item, call):
    if not os.environ.get("FYP_TEST_DETAILS"):
        return
    d = _detail(item)
    if call.when == "call" or (call.when == "setup" and call.excinfo is not None):
        d["duration_s"] = round(call.duration, 3)
        if call.excinfo is None:
            d["outcome"] = "passed"
        elif call.excinfo.errisinstance(pytest.skip.Exception):
            d["outcome"] = "skipped"
        elif call.excinfo.errisinstance(pytest.xfail.Exception):          # pytest.xfail("reason") inside a test
            d["outcome"] = "xfailed"
            d["message"] = str(call.excinfo.value).strip()
        else:
            xfail = item.get_closest_marker("xfail")
            if xfail is not None and call.when == "call":
                d["outcome"] = "xfailed"                        # known limitation, documented in the marker
                d["message"] = xfail.kwargs.get("reason", "")
                return
            d["outcome"] = "failed" if call.when == "call" else "error"
            d["message"] = str(call.excinfo.value).strip().splitlines()[0][:400] if str(call.excinfo.value).strip() \
                else call.excinfo.typename


def pytest_sessionfinish(session, exitstatus):
    if not os.environ.get("FYP_TEST_DETAILS") or not _details:
        return
    existing = {}
    if _DETAILS_FILE.exists():
        try:
            existing = {d["nodeid"]: d for d in _json.loads(_DETAILS_FILE.read_text(encoding="utf-8"))}
        except (ValueError, KeyError):
            existing = {}
    existing.update(_details)
    _DETAILS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _DETAILS_FILE.write_text(_json.dumps(list(existing.values()), indent=1, ensure_ascii=False), encoding="utf-8")
