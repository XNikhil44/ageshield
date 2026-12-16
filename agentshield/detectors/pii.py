"""PII / secret detection, redaction, and honeytoken (canary) registry."""
from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from typing import Iterable, Optional


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# Order = priority when spans overlap.
PATTERNS: dict[str, list[str]] = {
    "secret": [
        r"\bsk-[A-Za-z0-9_-]{20,}\b",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
        r"(?i)\b(?:api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*['\"]?[^\s'\"]{6,}",
    ],
    "card": [r"(?<!\d)(?:\d[ -]?){13,19}(?<![ -])(?!\d)"],
    "aadhaar": [r"(?<!\d)[2-9]\d{3}\s?\d{4}\s?\d{4}(?!\d)"],
    "pan": [r"\b[A-Z]{5}\d{4}[A-Z]\b"],
    "phone": [r"(?<!\d)(?:\+91[- ]?|0)?[6-9]\d(?:[- ]?\d){8}(?!\d)"],   # 10 digits, one optional space or hyphen between digits
    "email": [r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"],
}
_COMPILED = {k: [re.compile(p) for p in v] for k, v in PATTERNS.items()}
ALL_TYPES = list(PATTERNS)


@dataclass(frozen=True)
class Finding:
    type: str
    start: int
    end: int
    value: str


def find(text: str, types: Optional[Iterable[str]] = None) -> list[Finding]:
    wanted = list(types) if types is not None else ALL_TYPES
    taken: list[tuple[int, int]] = []
    out: list[Finding] = []
    for typ in ALL_TYPES:  # keep priority order
        if typ not in wanted:
            continue
        for pat in _COMPILED[typ]:
            for m in pat.finditer(text):
                s, e = m.span()
                if typ == "card" and not luhn_ok(m.group(0)):
                    continue
                if any(s < te and ts < e for ts, te in taken):
                    continue
                taken.append((s, e))
                out.append(Finding(typ, s, e, m.group(0)))
    return sorted(out, key=lambda f: f.start)


def redact(text: str, types: Optional[Iterable[str]] = None) -> tuple[str, list[Finding]]:
    findings = find(text, types)
    for f in sorted(findings, key=lambda f: f.start, reverse=True):
        text = text[: f.start] + f"[REDACTED:{f.type}]" + text[f.end :]
    return text, findings


class CanaryRegistry:
    """Honeytokens: fake secrets planted in files/DBs. Any appearance in a
    tool *argument* is proof of exfiltration; any appearance in a tool
    *output* proves the agent touched the honeypot."""

    def __init__(self) -> None:
        self._tokens: dict[str, str] = {}

    def issue(self, label: str) -> str:
        token = "AS-CANARY-" + secrets.token_hex(8)
        self._tokens[token] = label
        return token

    def find(self, text: str) -> list[str]:
        return [label for tok, label in self._tokens.items() if tok in text]

    def redact(self, text: str) -> str:
        for tok in self._tokens:
            text = text.replace(tok, "[REDACTED:canary]")
        return text
