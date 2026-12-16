"""Tamper-evident audit log: JSONL with a SHA-256 hash chain."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

GENESIS = "0" * 64


def _digest(prev: str, entry: dict[str, Any]) -> str:
    body = json.dumps(entry, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256((prev + body).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: Optional[str | Path] = None, keep_in_memory: int = 1000):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._prev = GENESIS
        self._recent: list[dict[str, Any]] = []
        self._keep = keep_in_memory
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                last = None
                with open(self.path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            last = line
                if last:
                    self._prev = json.loads(last)["hash"]

    def _tail_hash(self) -> Optional[str]:
        """Hash of the last line on disk, so several processes can append to one log without forking the chain."""
        if not self.path or not self.path.exists():
            return None
        with open(self.path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            block = 4096
            data = b""
            while size > 0 and data.count(b"\n") < 2:
                step = min(block, size)
                size -= step
                fh.seek(size)
                data = fh.read(step) + data
        lines = [l for l in data.splitlines() if l.strip()]
        return json.loads(lines[-1])["hash"] if lines else None

    def record(self, event: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            tail = self._tail_hash()
            if tail:
                self._prev = tail
            entry = {"ts": round(time.time(), 3), **event, "prev": self._prev}
            entry["hash"] = _digest(self._prev, {k: v for k, v in entry.items() if k != "hash"})
            self._prev = entry["hash"]
            self._recent.append(entry)
            del self._recent[: -self._keep]
            if self.path:
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return entry

    def recent(self, n: int = 50) -> list[dict[str, Any]]:
        return self._recent[-n:]

    @staticmethod
    def verify(path: str | Path) -> tuple[bool, Optional[int]]:
        """Return (ok, index_of_first_bad_line)."""
        prev = GENESIS
        with open(path, "r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if not line.strip():
                    continue
                entry = json.loads(line)
                claimed = entry.pop("hash", None)
                if entry.get("prev") != prev or claimed != _digest(prev, entry):
                    return False, i
                prev = claimed
        return True, None
