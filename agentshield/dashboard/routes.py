"""Dashboard HTTP routes. Everything is protected by AGENTSHIELD_DASHBOARD_TOKEN (fail closed if unset)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ..audit import AuditLog
from .store import ApprovalQueue, load_events, session_events, summarize

INDEX = Path(__file__).with_name("index.html")


class ApprovalIn(BaseModel):
    session_id: str
    tool: str
    args: dict[str, Any] = {}
    reasons: list[str] = []
    risk: float = 0.0


class DecisionIn(BaseModel):
    approve: bool
    by: str = "dashboard"


def build_router(audit: AuditLog, queue: ApprovalQueue, agent_auth: Any = None) -> APIRouter:
    r = APIRouter()
    agent_deps = [Depends(agent_auth)] if agent_auth else []

    def auth(authorization: Optional[str] = Header(default=None)) -> None:
        token = os.getenv("AGENTSHIELD_DASHBOARD_TOKEN", "")
        if not token:
            raise HTTPException(503, "dashboard disabled: set AGENTSHIELD_DASHBOARD_TOKEN to enable it")
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(401, "bad or missing dashboard token")

    def events() -> list[dict[str, Any]]:
        return load_events(audit.path) if audit.path else audit.recent(1000)

    @r.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def page() -> str:        # static shell only; data calls below need the token
        return INDEX.read_text(encoding="utf-8")

    @r.get("/dashboard/api/summary", dependencies=[Depends(auth)])
    def summary(bucket: int = 3600) -> dict[str, Any]:
        return summarize(events(), max(60, bucket))

    @r.get("/dashboard/api/sessions/{session_id}", dependencies=[Depends(auth)])
    def session(session_id: str) -> list[dict[str, Any]]:
        return session_events(events(), session_id)

    @r.get("/dashboard/api/verify", dependencies=[Depends(auth)])
    def verify() -> dict[str, Any]:
        if not audit.path or not Path(audit.path).exists():
            return {"ok": True, "checked": 0, "note": "no on-disk audit log"}
        ok, bad = AuditLog.verify(audit.path)
        return {"ok": ok, "first_bad_line": bad}

    @r.get("/dashboard/api/approvals", dependencies=[Depends(auth)])
    def approvals(status: Optional[str] = None) -> list[dict[str, Any]]:
        return queue.list(status)

    @r.post("/dashboard/api/approvals/{rid}", dependencies=[Depends(auth)])
    def decide(rid: str, body: DecisionIn) -> dict[str, Any]:
        try:
            item = queue.decide(rid, body.approve, body.by[:40])
        except KeyError:
            raise HTTPException(404, "unknown approval request") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        audit.record({"session": item["session"], "kind": "approval_decision", "verdict": "allow" if body.approve else "block",
                      "risk": item["risk"], "reasons": [f"human {'approved' if body.approve else 'denied'} {item['tool']}"],
                      "rules": [], "tool": item["tool"], "decided_by": item["decided_by"]})
        return item

    # agent-facing (same trust level as the rest of the sidecar API)
    @r.post("/v1/approvals", dependencies=agent_deps)
    def submit(body: ApprovalIn) -> dict[str, str]:
        return {"id": queue.submit(body.session_id, body.tool, body.args, body.reasons, body.risk)}

    @r.get("/v1/approvals/{rid}", dependencies=agent_deps)
    def poll(rid: str) -> dict[str, Any]:
        for it in queue.list():
            if it["id"] == rid:
                return {"id": rid, "status": it["status"]}
        raise HTTPException(404, "unknown approval request")

    return r
