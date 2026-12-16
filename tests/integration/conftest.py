"""Integration-test helpers: record each scenario's outcome for the test report."""
import json
from pathlib import Path

import pytest

from src.config import ROOT

RESULTS_FILE = ROOT / "reports" / "tests" / "integration_results.json"
_records = []


@pytest.fixture
def record(request):
    """record(**fields): store a scenario outcome (written to reports/tests/integration_results.json)."""
    def _record(**fields):
        _records.append({"test": request.node.nodeid.split("::", 1)[-1], "file": Path(request.node.fspath).name,
                         **fields})
    return _record


def pytest_sessionfinish(session, exitstatus):
    if not _records:
        return
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if RESULTS_FILE.exists():
        try:
            existing = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    keep = [r for r in existing if r["test"] not in {x["test"] for x in _records}]
    RESULTS_FILE.write_text(json.dumps(keep + _records, indent=2, ensure_ascii=False), encoding="utf-8")


def summarise(result) -> dict:
    """Compact view of a VerificationResult for the report."""
    d = result.to_dict()
    return {"article": d["article"].splitlines()[0][:100], "language": d["language"], "verdict": d["verdict"],
            "final_score": d["final_score"], "p_real": d["classifier"]["p_real"] if d["classifier"] else None,
            "evidence_score": d["fusion"].get("evidence_score"), "claims": [c["text"][:100] for c in d["claims"]],
            "evidence": [(e["domain"], e["nli_label"], e["similarity"], e["credibility"]) for e in d["evidence"]],
            "source_status": d["source_status"], "total_s": d["timings_s"].get("total")}
