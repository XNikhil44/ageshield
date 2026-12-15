"""Core data types shared across the firewall."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    ALLOW = "allow"
    FLAG = "flag"  # content admitted, but the session is tightened
    REQUIRE_APPROVAL = "require_approval"  # human-in-the-loop
    BLOCK = "block"


@dataclass
class ContextChunk:
    text: str
    source: str  # "user" | "system" | "tool:<name>" | "web" | "file"
    trusted: bool = False


@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any]


@dataclass
class Decision:
    verdict: Verdict
    reasons: list[str] = field(default_factory=list)
    rule_ids: list[str] = field(default_factory=list)
    risk: float = 0.0
    redacted_output: Any = None

    @property
    def allowed(self) -> bool:
        return self.verdict in (Verdict.ALLOW, Verdict.FLAG)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "reasons": self.reasons,
            "rule_ids": self.rule_ids,
            "risk": round(self.risk, 3),
            "redacted_output": self.redacted_output,
        }


class ToolBlocked(Exception):
    """Raised by guarded tool wrappers when the firewall blocks a call."""

    def __init__(self, decision: Decision):
        super().__init__("; ".join(decision.reasons) or decision.verdict.value)
        self.decision = decision


class ApprovalRequired(ToolBlocked):
    """Raised when a call needs human approval and none was granted."""
