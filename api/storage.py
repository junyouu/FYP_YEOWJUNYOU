"""Request log for the dashboard's analytics page: one SQLite row per /verify request.

Only a short preview of each article is stored (first PREVIEW_CHARS characters), not the full text.
"""
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

PREVIEW_CHARS = 160
VERDICTS = ("True", "False", "Uncertain")

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT    NOT NULL,          -- UTC, ISO 8601
    status        TEXT    NOT NULL,          -- ok | rejected | error
    system_version TEXT,
    language      TEXT,
    verdict       TEXT,
    final_score   REAL,
    confidence    REAL,
    p_real        REAL,
    evidence_score REAL,
    n_claims      INTEGER,
    n_evidence    INTEGER,
    n_words       INTEGER,
    total_s       REAL,
    timings       TEXT,                      -- JSON of the pipeline's per-step timings
    preview       TEXT,
    message       TEXT                       -- reason for a rejected or failed request
)
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RequestLog:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.execute(SCHEMA)

    def _connect(self):
        return sqlite3.connect(self.path)

    def _insert(self, **row) -> int:
        row.setdefault("created_at", _now())
        cols = ", ".join(row)
        with self._lock, self._connect() as con:
            cur = con.execute(f"INSERT INTO requests ({cols}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
            return cur.lastrowid

    def log_result(self, result: dict, system_version: str, n_words: int) -> int:
        fusion = result.get("fusion") or {}
        return self._insert(
            status="ok", system_version=system_version, language=result.get("language"),
            verdict=result.get("verdict"), final_score=result.get("final_score"),
            confidence=result.get("confidence"), p_real=fusion.get("p_real"),
            evidence_score=fusion.get("evidence_score"), n_claims=len(result.get("claims") or []),
            n_evidence=len(result.get("evidence") or []), n_words=n_words,
            total_s=(result.get("timings_s") or {}).get("total"), timings=json.dumps(result.get("timings_s") or {}),
            preview=(result.get("article") or "")[:PREVIEW_CHARS])

    def log_failure(self, status: str, message: str, article: str, system_version: str, n_words: int | None) -> int:
        return self._insert(status=status, system_version=system_version, n_words=n_words,
                            preview=(article or "")[:PREVIEW_CHARS], message=message[:500])

    def stats(self, days: int = 14, recent: int = 10) -> dict:
        """Totals, verdicts by language, checks per day for the last `days` days (UTC), and the latest checks."""
        with self._connect() as con:
            con.row_factory = sqlite3.Row
            status = dict(con.execute("SELECT status, COUNT(*) FROM requests GROUP BY status").fetchall())
            ok = con.execute("SELECT COUNT(*) n, AVG(total_s) avg_s, AVG(n_evidence) avg_ev "
                             "FROM requests WHERE status = 'ok'").fetchone()
            by_lang = {}
            for r in con.execute("SELECT language, verdict, COUNT(*) n FROM requests WHERE status = 'ok' "
                                 "GROUP BY language, verdict"):
                by_lang.setdefault(r["language"], {v: 0 for v in VERDICTS})[r["verdict"]] = r["n"]
            start = (datetime.now(timezone.utc) - timedelta(days=days - 1)).date()
            counts = dict(con.execute("SELECT substr(created_at, 1, 10) d, COUNT(*) FROM requests "
                                      "WHERE status = 'ok' AND created_at >= ? GROUP BY d",
                                      (start.isoformat(),)).fetchall())
            per_day = [{"date": (start + timedelta(days=i)).isoformat(),
                        "count": counts.get((start + timedelta(days=i)).isoformat(), 0)} for i in range(days)]
            latest = [dict(r) for r in con.execute(
                "SELECT created_at, status, language, verdict, final_score, total_s, preview, message "
                "FROM requests ORDER BY id DESC LIMIT ?", (recent,))]
        verdicts = {v: sum(d.get(v, 0) for d in by_lang.values()) for v in VERDICTS}
        return {"total_checks": ok["n"], "rejected": status.get("rejected", 0), "errors": status.get("error", 0),
                "avg_seconds": None if ok["avg_s"] is None else round(ok["avg_s"], 1),
                "avg_evidence": None if ok["avg_ev"] is None else round(ok["avg_ev"], 1),
                "verdicts": verdicts, "by_language": by_lang, "per_day": per_day, "recent": latest}
