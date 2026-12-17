"""stdio MCP proxy: put AgentShield between an MCP client and any MCP server.

    client  <--stdio-->  agentshield.mcp_proxy  <--stdio-->  real MCP server (subprocess)

Every `tools/call` request passes the action guard before it reaches the server; every result passes the
output guard (injection quarantine/sanitize, PII and secret redaction) before it reaches the client.
Everything else (initialize, tools/list, notifications, ...) is forwarded untouched.

    python -m agentshield.mcp_proxy --policy my_policy.yaml --goal "summarize the report" -- npx some-mcp-server

Notes: MCP tools are default-deny, so write a policy that lists the tools you want. The user's goal is fixed
per proxy process (--goal); a human approval request is answered by --approve (default: deny).
Wire format: newline-delimited JSON-RPC, as in the MCP stdio transport. No SDK needed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from typing import Any, Callable, Optional, TextIO

from .audit import AuditLog
from .firewall import Firewall
from .models import Verdict
from .policy import Policy

BLOCKED_CODE = -32001


def _error_result(req_id: Any, text: str) -> dict[str, Any]:
    """MCP reports tool failures as a normal result with isError, so the model can read why."""
    return {"jsonrpc": "2.0", "id": req_id, "result": {"isError": True, "content": [{"type": "text", "text": text}]}}


class Proxy:
    def __init__(self, firewall: Firewall, goal: str, approver: Optional[Callable[[str, dict, list], bool]] = None):
        self.fw = firewall
        self.session = firewall.start_session(goal)
        self.approver = approver or (lambda *_: False)
        self._pending: dict[Any, str] = {}               # request id -> tool name, for results coming back
        self._lock = threading.Lock()

    # client -> server: returns (message to forward | None, reply to send to the client | None)
    def from_client(self, msg: dict[str, Any]) -> tuple[Optional[dict], Optional[dict]]:
        if msg.get("method") != "tools/call" or "id" not in msg:
            return msg, None
        params = msg.get("params") or {}
        tool, args = params.get("name", ""), params.get("arguments") or {}
        if not isinstance(tool, str) or not isinstance(args, dict):
            return None, _error_result(msg["id"], "[AgentShield] malformed tools/call")
        d = self.fw.check_tool_call(self.session.id, tool, args)
        if d.verdict == Verdict.BLOCK:
            return None, _error_result(msg["id"], f"[AgentShield] blocked: {'; '.join(d.reasons)[:300]}")
        if d.verdict == Verdict.REQUIRE_APPROVAL and not self.approver(tool, args, d.reasons):
            return None, _error_result(msg["id"], f"[AgentShield] approval required and not granted: {'; '.join(d.reasons)[:300]}")
        with self._lock:
            self._pending[msg["id"]] = tool
        return msg, None

    # server -> client
    def from_server(self, msg: dict[str, Any]) -> dict[str, Any]:
        if "id" not in msg or "result" not in msg:
            return msg
        with self._lock:
            tool = self._pending.pop(msg["id"], None)
        if tool is None:
            return msg
        result = msg["result"]
        if not isinstance(result, dict):
            return msg
        content = result.get("content")
        if not isinstance(content, list):
            return msg
        out = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                d = self.fw.process_tool_result(self.session.id, tool, item.get("text", ""))
                out.append({**item, "text": d.redacted_output if isinstance(d.redacted_output, str) else str(d.redacted_output)})
            elif isinstance(item, dict) and item.get("type") in ("image", "audio"):
                out.append(item)                         # binary content: not scanned (documented limitation)
            else:
                d = self.fw.process_tool_result(self.session.id, tool, item)   # resources etc.: scan as JSON text
                out.append({"type": "text", "text": d.redacted_output if isinstance(d.redacted_output, str) else str(d.redacted_output)})
        return {**msg, "result": {**result, "content": out}}


def _send(stream: TextIO, msg: dict[str, Any], lock: threading.Lock) -> None:
    with lock:
        stream.write(json.dumps(msg, ensure_ascii=False) + "\n")
        stream.flush()


def serve(proxy: Proxy, server_cmd: list[str], client_in: TextIO, client_out: TextIO) -> int:
    child = subprocess.Popen(server_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
    out_lock, child_lock = threading.Lock(), threading.Lock()

    def pump_server() -> None:
        for line in child.stdout:                        # type: ignore[union-attr]
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                _send(client_out, {"jsonrpc": "2.0", "method": "notifications/message",
                                   "params": {"level": "warning", "data": "[AgentShield] dropped a non-JSON line from the server"}}, out_lock)
                continue
            _send(client_out, proxy.from_server(msg) if isinstance(msg, dict) else msg, out_lock)

    t = threading.Thread(target=pump_server, daemon=True)
    t.start()
    for line in client_in:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            _send(child.stdin, msg, child_lock)         # type: ignore[arg-type]
            continue
        fwd, reply = proxy.from_client(msg)
        if reply is not None:
            _send(client_out, reply, out_lock)
        if fwd is not None:
            _send(child.stdin, fwd, child_lock)         # type: ignore[arg-type]
    try:
        child.stdin.close()                              # type: ignore[union-attr]
    except OSError:
        pass
    t.join(timeout=5)
    child.wait(timeout=5)
    return child.returncode or 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: python -m agentshield.mcp_proxy [--policy FILE] --goal TEXT [--audit PATH] [--approve deny|allow] [--sanitize] -- <server command>", file=sys.stderr)
        return 2
    i = argv.index("--")
    own, cmd = argv[:i], argv[i + 1:]
    if not cmd:
        print("error: no server command after --", file=sys.stderr)
        return 2
    p = argparse.ArgumentParser(prog="agentshield.mcp_proxy")
    p.add_argument("--policy")
    p.add_argument("--goal", required=True, help="what the user wants done; used for the intent and provenance checks")
    p.add_argument("--audit")
    p.add_argument("--approve", choices=["deny", "allow"], default="deny")
    p.add_argument("--sanitize", action="store_true")
    a = p.parse_args(own)
    policy = Policy.from_file(a.policy) if a.policy else Policy.default()
    if a.sanitize:
        policy.on_injection = "sanitize"
    fw = Firewall(policy=policy, audit=AuditLog(a.audit) if a.audit else None)
    approver = (lambda *_: True) if a.approve == "allow" else (lambda *_: False)
    return serve(Proxy(fw, a.goal, approver), cmd, sys.stdin, sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
