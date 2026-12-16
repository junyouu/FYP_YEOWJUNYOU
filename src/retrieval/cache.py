"""Small JSON disk cache for search results.

Saves API quota during development and makes evaluations repeatable: the same query
returns the same evidence until the entry expires.
"""
import json
import logging
import os
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)


class JsonCache:
    def __init__(self, path: Path, ttl_hours: float = 24):
        self.path = Path(path)
        self.ttl_s = ttl_hours * 3600
        self._lock = threading.Lock()
        try:
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            self._data = {}

    def get(self, key: str):
        entry = self._data.get(key)
        if entry is None or time.time() - entry["t"] > self.ttl_s:
            return None
        return entry["v"]

    def set(self, key: str, value) -> None:
        with self._lock:
            self._data[key] = {"t": time.time(), "v": value}
            self._save()

    def _save(self, attempts: int = 5) -> None:
        """Best effort. On Windows another process (OneDrive sync, a second server or script using the same cache)
        can hold the file for a moment: retry briefly, then keep the entry in memory only (saved with the next one)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")          # one temporary file per process
        for i in range(attempts):
            try:
                tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.path)
                return
            except PermissionError:
                time.sleep(0.2 * (i + 1))
        tmp.unlink(missing_ok=True)
        log.warning("cache %s not saved (file in use); kept in memory", self.path.name)
