"""Aggregation over the hash-chained audit log, and the approval queue."""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional


def load_events(path: Optional[str | Path], limit: int = 20000) -> list[dict[str, Any]]:
    """Read the newest `limit` audit entries. Bad lines are skipped (verification is a separate endpoint)."""
    if not path or not Path(path).exists():
        return []
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out[-limit:]


def _bucket(ts: float, width: int) -> int:
    return int(ts // width) * width


def summarize(events: list[dict[str, Any]], bucket_seconds: int = 3600) -> dict[str, Any]:
    """Totals, verdict mix, top reasons/rules/tools, per-session table and a time series."""
    verdicts: Counter[str] = Counter()
    rules: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    tools: dict[str, Counter[str]] = defaultdict(Counter)
    series: dict[int, Counter[str]] = defaultdict(Counter)
    sessions: dict[str, dict[str, Any]] = {}

    for e in events:
        sid = e.get("session", "?")
        s = sessions.setdefault(sid, {"session": sid, "goal": "", "start": e.get("ts"), "end": e.get("ts"),
                                      "events": 0, "blocked": 0, "approvals": 0, "flagged": 0, "max_risk": 0.0})
        s["end"] = e.get("ts", s["end"])
        s["events"] += 1
        if e.get("kind") == "session_start":
            s["goal"] = str(e.get("goal", "")).strip().strip('"')   # audit previews are JSON-quoted
            continue
        v = str(e.get("verdict") or "").upper()   # audit stores enum values in lower case
        if not v:
            continue
        verdicts[v] += 1
        s["max_risk"] = max(s["max_risk"], float(e.get("risk", 0.0)))
        s["blocked"] += v == "BLOCK"
        s["approvals"] += v == "REQUIRE_APPROVAL"
        s["flagged"] += v == "FLAG"
        for r in e.get("rules", []):
            rules[r] += 1
        if v in ("BLOCK", "REQUIRE_APPROVAL"):
            for r in e.get("reasons", [])[:2]:
                reasons[r[:120]] += 1
        if e.get("kind") == "tool_call" and e.get("tool"):
            tools[e["tool"]][v] += 1
        if e.get("ts"):
            series[_bucket(e["ts"], bucket_seconds)][v] += 1

    total = sum(verdicts.values())
    risky = verdicts["BLOCK"] + verdicts["REQUIRE_APPROVAL"]
    return {
        "total_decisions": total,
        "sessions": len(sessions),
        "block_rate": round(verdicts["BLOCK"] / total, 4) if total else 0.0,
        "intervention_rate": round(risky / total, 4) if total else 0.0,
        "verdicts": dict(verdicts),
        "top_rules": rules.most_common(10),
        "top_reasons": reasons.most_common(10),
        "tools": {t: dict(c) for t, c in sorted(tools.items())},
        "timeline": [{"t": t, **dict(c)} for t, c in sorted(series.items())],
        "session_table": sorted(sessions.values(), key=lambda s: s["end"] or 0, reverse=True)[:100],
    }


def session_events(events: list[dict[str, Any]], session_id: str) -> list[dict[str, Any]]:
    return [e for e in events if e.get("session") == session_id]


class ApprovalQueue:
    """Pending human-approval requests. An agent (or the sidecar) submits, a human decides in the dashboard.

    `wait()` blocks the caller until a decision arrives or the timeout passes; a timeout counts as DENY,
    so an unattended queue fails closed.
    """

    def __init__(self, ttl_seconds: float = 300.0):
        self._items: dict[str, dict[str, Any]] = {}
        self._events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self.ttl = ttl_seconds

    def submit(self, session: str, tool: str, args: dict[str, Any], reasons: list[str], risk: float = 0.0) -> str:
        rid = uuid.uuid4().hex[:12]
        with self._lock:
            self._items[rid] = {"id": rid, "session": session, "tool": tool, "args": args, "reasons": reasons,
                                "risk": risk, "created": time.time(), "status": "pending", "decided_by": None}
            self._events[rid] = threading.Event()
        return rid

    def decide(self, rid: str, approve: bool, by: str = "dashboard") -> dict[str, Any]:
        with self._lock:
            item = self._items.get(rid)
            if item is None:
                raise KeyError(rid)
            self._expire(item)
            if item["status"] != "pending":
                raise ValueError(f"request already {item['status']}")
            item.update(status="approved" if approve else "denied", decided_by=by, decided=time.time())
            self._events[rid].set()
            return dict(item)

    def _expire(self, item: dict[str, Any]) -> None:
        if item["status"] == "pending" and time.time() - item["created"] > self.ttl:
            item.update(status="expired", decided=time.time())
            self._events[item["id"]].set()

    def wait(self, rid: str, timeout: float = 60.0) -> bool:
        ev = self._events[rid]
        ev.wait(timeout)
        with self._lock:
            item = self._items[rid]
            self._expire(item)
            return item["status"] == "approved"

    def list(self, status: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            for it in self._items.values():
                self._expire(it)
            rows = [dict(i) for i in self._items.values() if status in (None, i["status"])]
        return sorted(rows, key=lambda r: r["created"], reverse=True)

    def as_approver(self, session: str, timeout: float = 60.0):
        """Adapter matching `Firewall.guard(approver=...)` and the agent's approver signature."""
        def approver(decision: Any, tool: str, args: dict[str, Any]) -> bool:
            rid = self.submit(session, tool, args, list(getattr(decision, "reasons", [])), float(getattr(decision, "risk", 0.0)))
            return self.wait(rid, timeout)
        return approver
