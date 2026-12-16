"""HTTP sidecar: language-agnostic API so any agent framework can call the firewall.

Run:  uvicorn agentshield.api:app --port 8080
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from .audit import AuditLog
from .firewall import Firewall
from .dashboard.routes import build_router
from .dashboard.store import ApprovalQueue
from .policy import Policy


class SessionIn(BaseModel):
    goal: str
    session_id: Optional[str] = None


class IngestIn(BaseModel):
    session_id: str
    text: str
    source: str = "web"
    trusted: bool = False


class ToolCheckIn(BaseModel):
    session_id: str
    tool: str
    args: dict[str, Any] = {}


class ToolResultIn(BaseModel):
    session_id: str
    tool: str
    output: Any


def create_app(firewall: Optional[Firewall] = None) -> FastAPI:
    if firewall is None:
        policy_path = os.getenv("AGENTSHIELD_POLICY")
        policy = Policy.from_file(policy_path) if policy_path else Policy.default()
        audit_path = os.getenv("AGENTSHIELD_AUDIT", "audit/agentshield.audit.jsonl")
        detector = None
        ml_path = os.getenv("AGENTSHIELD_ML_MODEL")  # trained classifier; rules + ML when set
        if ml_path:
            from .ml.models import load_detector
            detector = load_detector(ml_path)
        firewall = Firewall(policy=policy, audit=AuditLog(audit_path), injection=detector)
    fw = firewall
    app = FastAPI(title="AgentShield", version="0.1.0")

    def api_auth(authorization: Optional[str] = Header(default=None)) -> None:
        """Opt-in: when AGENTSHIELD_API_KEY is set, every /v1 route needs `Authorization: Bearer <key>`."""
        key = os.getenv("AGENTSHIELD_API_KEY", "")
        if key and not secrets.compare_digest((authorization or "").removeprefix("Bearer ").strip().encode(), key.encode()):
            raise HTTPException(401, "bad or missing API key")

    def _session(session_id: str) -> None:
        try:
            fw.get_session(session_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/sessions", dependencies=[Depends(api_auth)])
    def create_session(body: SessionIn) -> dict[str, str]:
        return {"session_id": fw.start_session(body.goal, body.session_id).id}

    @app.post("/v1/ingest", dependencies=[Depends(api_auth)])
    def ingest(body: IngestIn) -> dict[str, Any]:
        _session(body.session_id)
        return fw.ingest(body.session_id, body.text, body.source, body.trusted).to_dict()

    @app.post("/v1/tool-call/check", dependencies=[Depends(api_auth)])
    def check(body: ToolCheckIn) -> dict[str, Any]:
        _session(body.session_id)
        return fw.check_tool_call(body.session_id, body.tool, body.args).to_dict()

    @app.post("/v1/tool-result", dependencies=[Depends(api_auth)])
    def tool_result(body: ToolResultIn) -> dict[str, Any]:
        _session(body.session_id)
        return fw.process_tool_result(body.session_id, body.tool, body.output).to_dict()

    @app.get("/v1/audit/recent", dependencies=[Depends(api_auth)])
    def audit_recent(n: int = 50) -> list[dict[str, Any]]:
        return fw.audit.recent(min(n, 500))

    @app.get("/v1/audit/verify", dependencies=[Depends(api_auth)])
    def audit_verify() -> dict[str, Any]:
        if not fw.audit.path or not Path(fw.audit.path).exists():
            return {"ok": True, "checked": 0, "note": "no on-disk audit log"}
        ok, bad = AuditLog.verify(fw.audit.path)
        return {"ok": ok, "first_bad_line": bad}

    app.include_router(build_router(fw.audit, ApprovalQueue(), api_auth))
    return app


app = create_app()
