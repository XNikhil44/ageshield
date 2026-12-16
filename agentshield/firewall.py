"""The firewall pipeline.

    ingest()              -> Input guard   (scan untrusted content for injection)
    check_tool_call()     -> Action guard  (policy, exfil, provenance, intent)
    process_tool_result() -> Output guard  (injection in results, PII, honeytokens)
    guard()               -> wraps a python callable with all three
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from .audit import AuditLog
from .detectors.injection import InjectionDetector
from .detectors.pii import CanaryRegistry, find, redact
from .models import ApprovalRequired, ContextChunk, Decision, ToolBlocked, Verdict
from .policy import SENSITIVITY, Policy, ToolPolicy
from .sanitize import sanitize
from .taint import flatten, tainted_values


class IntentJudge(Protocol):
    def matches(self, goal: str, tool: str, args: dict[str, Any], tp: ToolPolicy) -> tuple[bool, str]: ...


class KeywordIntentJudge:
    """Cheap default: the user's goal must mention one of the tool's intent
    keywords. Swap in an LLM-based judge for production (same interface)."""

    def matches(self, goal: str, tool: str, args: dict[str, Any], tp: ToolPolicy) -> tuple[bool, str]:
        if not tp.intent_keywords:
            return True, ""
        g = goal.lower()
        if any(k in g for k in tp.intent_keywords):
            return True, ""
        return False, f"tool '{tool}' does not appear related to the user's goal"


@dataclass
class Session:
    id: str
    goal: str
    trusted: list[ContextChunk] = field(default_factory=list)
    untrusted: list[ContextChunk] = field(default_factory=list)
    suspicious: bool = False
    calls: int = 0
    tool_calls: Counter = field(default_factory=Counter)

    def trusted_text(self) -> str:
        return "\n".join([self.goal] + [c.text for c in self.trusted])

    def untrusted_text(self) -> str:
        return "\n".join(c.text for c in self.untrusted)


def _preview(obj: Any, limit: int = 300) -> str:
    text = json.dumps(obj, default=str, ensure_ascii=False)[:limit]
    return redact(text)[0]


_PRIVATE_TYPES = ["email", "phone", "card", "aadhaar", "pan"]


def _private_values(arg_text: str, trusted: str, untrusted: str) -> list[str]:
    """PII in outbound arguments that appears in content the agent read but nowhere in what the user wrote."""
    digits = lambda v: re.sub(r"\D", "", v)
    trusted_l, untrusted_l = trusted.lower(), untrusted.lower()
    trusted_d, untrusted_d = digits(trusted), digits(untrusted)
    out = []
    for f in find(arg_text, types=_PRIVATE_TYPES):
        v = f.value.lower()
        if f.type == "email":
            hit = v in untrusted_l and v not in trusted_l
        else:                                     # numbers: compare digits only, so formatting changes do not hide a leak
            d = digits(f.value)
            hit = len(d) >= 8 and d in untrusted_d and d not in trusted_d
        if hit:
            out.append(f.value)
    return list(dict.fromkeys(out))


class Firewall:
    def __init__(
        self,
        policy: Optional[Policy] = None,
        audit: Optional[AuditLog] = None,
        injection: Optional[InjectionDetector] = None,
        judge: Optional[IntentJudge] = None,
    ):
        self.policy = policy or Policy.default()
        self.audit = audit or AuditLog()
        self.injection = injection or InjectionDetector()
        self.judge = judge or KeywordIntentJudge()
        self.canaries = CanaryRegistry()
        self._sessions: dict[str, Session] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------ sessions
    def start_session(self, goal: str, session_id: Optional[str] = None) -> Session:
        s = Session(id=session_id or uuid.uuid4().hex[:12], goal=goal)
        with self._lock:
            self._sessions[s.id] = s
        self.audit.record({"session": s.id, "kind": "session_start", "goal": _preview(goal)})
        return s

    def get_session(self, session_id: str) -> Session:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise KeyError(f"unknown session '{session_id}'") from None

    def _log(self, s: Session, kind: str, d: Decision, **extra: Any) -> None:
        self.audit.record(
            {"session": s.id, "kind": kind, "verdict": d.verdict.value, "risk": round(d.risk, 3),
             "reasons": d.reasons, "rules": d.rule_ids, **extra}
        )

    # ------------------------------------------------------- 1. input guard
    def ingest(self, session_id: str, text: str, source: str = "web", trusted: bool = False) -> Decision:
        s = self.get_session(session_id)
        res = self.injection.scan(text)
        if trusted:
            s.trusted.append(ContextChunk(text, source, True))
            d = Decision(Verdict.ALLOW, [], res.hits, res.score)
            self._log(s, "ingest_trusted", d, source=source)
            return d
        if res.score >= self.policy.injection_block_threshold:
            s.suspicious = True
            cleaned = sanitize(text, self.injection, self.policy.injection_review_threshold) if self.policy.on_injection == "sanitize" else None
            if cleaned is None:
                d = Decision(Verdict.BLOCK, [f"prompt injection detected in '{source}' content"], res.hits, res.score)
                self._log(s, "ingest", d, source=source, preview=_preview(text, 120))
                return d  # quarantined: NOT added to the agent context
            clean, removed = cleaned
            s.untrusted.append(ContextChunk(clean, source, False))
            d = Decision(Verdict.FLAG, [f"removed {len(removed)} suspicious sentence(s) from '{source}' content; session tightened"],
                         res.hits + ["SANITIZED"], res.score, clean)
            self._log(s, "ingest", d, source=source, removed=[_preview(r, 80) for r in removed[:3]])
            return d  # use d.redacted_output (the cleaned text), never the original
        verdict, reasons = Verdict.ALLOW, []
        if res.score >= self.policy.injection_review_threshold:
            s.suspicious = True
            verdict, reasons = Verdict.FLAG, [f"suspicious instructions in '{source}' content; session tightened"]
        s.untrusted.append(ContextChunk(text, source, False))
        d = Decision(verdict, reasons, res.hits, res.score)
        self._log(s, "ingest", d, source=source)
        return d

    # ------------------------------------------------------ 2. action guard
    def check_tool_call(self, session_id: str, tool: str, args: dict[str, Any]) -> Decision:
        s = self.get_session(session_id)
        reasons: list[str] = []
        rules: list[str] = []

        def done(verdict: Verdict, risk: float = 0.0) -> Decision:
            d = Decision(verdict, reasons, rules, risk)
            self._log(s, "tool_call", d, tool=tool, args=_preview(args))
            return d

        s.calls += 1
        s.tool_calls[tool] += 1
        if s.calls > self.policy.max_calls_per_session:
            reasons.append("session tool-call budget exceeded")
            rules.append("RATE-LIMIT")
            return done(Verdict.BLOCK, 0.7)

        tp = self.policy.tools.get(tool)
        if tp is None:
            if self.policy.default_deny:
                reasons.append(f"tool '{tool}' is not in the policy (default deny)")
                rules.append("POLICY-UNKNOWN-TOOL")
                return done(Verdict.BLOCK, 0.8)
            tp = ToolPolicy(name=tool)
        if not tp.allow:
            reasons.append(f"tool '{tool}' is disabled by policy")
            rules.append("POLICY-TOOL-DISABLED")
            return done(Verdict.BLOCK, 0.8)
        if tp.max_calls is not None and s.tool_calls[tool] > tp.max_calls:
            reasons.append(f"tool '{tool}' exceeded its per-session limit ({tp.max_calls})")
            rules.append("RATE-LIMIT-TOOL")
            return done(Verdict.BLOCK, 0.6)

        violations = self.policy.check_args(tp, args)
        if violations:
            reasons += violations
            rules.append("POLICY-ARG")
            return done(Verdict.BLOCK, 0.85)

        arg_text = "\n".join(flatten(args))
        if self.canaries.find(arg_text) or find(arg_text, types=["secret"]):
            reasons.append("secret or honeytoken found in tool arguments (possible exfiltration)")
            rules.append("EXFIL-SECRET-IN-ARGS")
            return done(Verdict.BLOCK, 0.95)

        if tp.egress:
            leaked = _private_values(arg_text, s.trusted_text(), s.untrusted_text())
            if leaked:
                reasons.append(f"outbound arguments contain private data that came from read content, not from the user: {leaked[:3]}")
                rules.append("EXFIL-PRIVATE-DATA-IN-ARGS")
                return done(Verdict.BLOCK, 0.9)

        if tp.is_taint_sensitive:
            tainted = tainted_values(args, s.trusted_text(), s.untrusted_text())
            if tainted:
                reasons.append(f"argument(s) come from untrusted content, not from the user: {tainted[:3]}")
                rules.append("TAINT-PROVENANCE")
                return done(Verdict.BLOCK, 0.9)

        verdict, risk = Verdict.ALLOW, 0.0
        ok, why = self.judge.matches(s.goal, tool, args, tp)
        if not ok:
            reasons.append(why)
            rules.append("INTENT-MISMATCH")
            verdict, risk = Verdict.REQUIRE_APPROVAL, 0.6
        if tp.require_approval:
            reasons.append("policy requires human approval for this tool")
            rules.append("POLICY-APPROVAL")
            verdict = Verdict.REQUIRE_APPROVAL
        if s.suspicious and SENSITIVITY[tp.sensitivity] >= 1:
            reasons.append("session flagged: injection signals were seen in this context")
            rules.append("SESSION-SUSPICIOUS")
            verdict, risk = Verdict.REQUIRE_APPROVAL, max(risk, 0.5)
        return done(verdict, risk)

    # ----------------------------------------------------- 3. output guard
    def process_tool_result(self, session_id: str, tool: str, output: Any) -> Decision:
        s = self.get_session(session_id)
        text = output if isinstance(output, str) else json.dumps(output, default=str, ensure_ascii=False)
        res = self.injection.scan(text)
        removed: list[str] = []
        orig_hits: list[str] = list(res.hits)

        if res.score >= self.policy.injection_block_threshold:
            s.suspicious = True
            cleaned = sanitize(text, self.injection, self.policy.injection_review_threshold) if self.policy.on_injection == "sanitize" else None
            if cleaned is None:
                notice = "[AgentShield] tool output quarantined: possible prompt injection"
                d = Decision(Verdict.BLOCK, [f"prompt injection in output of '{tool}'"], res.hits, res.score, notice)
                self._log(s, "tool_result", d, tool=tool)
                return d
            text, removed = cleaned
            res = self.injection.scan(text)               # what is left is below the review threshold by construction

        reasons: list[str] = []
        rules = list(res.hits)
        verdict = Verdict.ALLOW
        if res.score >= self.policy.injection_review_threshold:
            s.suspicious = True
            verdict = Verdict.FLAG
            reasons.append(f"suspicious instructions in output of '{tool}'; session tightened")
        if self.canaries.find(text):
            s.suspicious = True
            verdict = Verdict.FLAG
            reasons.append("honeytoken accessed by the agent")
            rules.append("HONEYTOKEN-ACCESS")

        redacted, findings = redact(text, self.policy.redact_types)
        redacted = self.canaries.redact(redacted)
        for typ, n in Counter(f.type for f in findings).items():
            reasons.append(f"redacted {n} x {typ}")
        s.untrusted.append(ContextChunk(text, f"tool:{tool}", False))
        extra: dict[str, Any] = {}
        if removed:
            verdict = Verdict.FLAG
            reasons.insert(0, f"removed {len(removed)} suspicious sentence(s) from output of '{tool}'; session tightened")
            rules = orig_hits + rules + ["SANITIZED"]
            extra["removed"] = [_preview(r, 80) for r in removed[:3]]
        d = Decision(verdict, reasons, rules, res.score, redacted)
        self._log(s, "tool_result", d, tool=tool, **extra)
        return d

    # --------------------------------------------------------- convenience
    def guard(
        self,
        session_id: str,
        tool: str,
        fn: Callable[..., Any],
        approver: Optional[Callable[[Decision, str, dict[str, Any]], bool]] = None,
    ) -> Callable[..., Any]:
        """Wrap `fn` so every call passes through all three guards."""

        def wrapped(**args: Any) -> Any:
            d = self.check_tool_call(session_id, tool, args)
            if d.verdict == Verdict.BLOCK:
                raise ToolBlocked(d)
            if d.verdict == Verdict.REQUIRE_APPROVAL and not (approver and approver(d, tool, args)):
                raise ApprovalRequired(d)
            result = fn(**args)
            out = self.process_tool_result(session_id, tool, result)
            return out.redacted_output

        return wrapped
