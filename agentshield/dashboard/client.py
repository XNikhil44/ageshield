"""Approver for an agent running in another process: asks the sidecar's dashboard queue and waits for a human."""
from __future__ import annotations

import os
import time
from typing import Any, Optional

import httpx


class HttpApprover:
    """Callable with the agent's approver signature `(tool, args, reasons) -> bool`.

    Fails closed: any network error, timeout or non-approved status returns False.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8080", api_key: Optional[str] = None, session: str = "agent-cli",
                 timeout: float = 120.0, poll: float = 1.0, client: Optional[httpx.Client] = None, on_wait=print):
        self.base, self.session, self.timeout, self.poll, self.on_wait = base_url.rstrip("/"), session, timeout, poll, on_wait
        key = api_key or os.getenv("AGENTSHIELD_API_KEY")
        self.client = client or httpx.Client(timeout=10.0, headers={"Authorization": f"Bearer {key}"} if key else {})

    def __call__(self, tool: str, args: dict[str, Any], reasons: list[str]) -> bool:
        try:
            r = self.client.post(f"{self.base}/v1/approvals", json={"session_id": self.session, "tool": tool, "args": args,
                                                                      "reasons": reasons, "risk": 0.0})
            r.raise_for_status()
            rid = r.json()["id"]
            self.on_wait(f"  waiting for a human in the dashboard: {tool}({str(args)[:80]})  [{self.base}/dashboard]")
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                st = self.client.get(f"{self.base}/v1/approvals/{rid}").json()["status"]
                if st != "pending":
                    return st == "approved"
                time.sleep(self.poll)
        except Exception as exc:  # noqa: BLE001  (fail closed)
            self.on_wait(f"  approval service unreachable ({type(exc).__name__}); denying")
        return False
