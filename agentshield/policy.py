"""Policy-as-code: YAML -> per-tool rules + argument validators."""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

import yaml

EMAIL_RE = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
SENSITIVITY = {"low": 0, "medium": 1, "high": 2}
DEFAULT_POLICY_PATH = Path(__file__).parent / "policies" / "default.yaml"


@dataclass
class ToolPolicy:
    name: str
    allow: bool = True
    sensitivity: str = "low"
    require_approval: bool = False
    taint_sensitive: Optional[bool] = None
    egress: bool = False                 # the tool sends its arguments outside (web search, HTTP): private data must not ride along
    intent_keywords: list[str] = field(default_factory=list)
    args: dict[str, dict[str, Any]] = field(default_factory=dict)
    max_calls: Optional[int] = None

    @property
    def is_taint_sensitive(self) -> bool:
        if self.taint_sensitive is None:
            return self.sensitivity == "high"
        return self.taint_sensitive


def _on_injection(v: Any) -> str:
    if v not in ("quarantine", "sanitize"):
        raise ValueError(f"on_injection must be 'quarantine' or 'sanitize', got {v!r}")
    return v


@dataclass
class Policy:
    tools: dict[str, ToolPolicy] = field(default_factory=dict)
    injection_block_threshold: float = 0.8
    injection_review_threshold: float = 0.5
    default_deny: bool = True
    redact_types: list[str] = field(default_factory=lambda: ["secret", "card", "aadhaar", "pan", "phone"])
    max_calls_per_session: int = 50
    on_injection: str = "quarantine"      # or "sanitize": drop only the injected sentences

    # ---- loading ----
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Policy":
        d = data.get("defaults", {})
        tools = {}
        for name, cfg in (data.get("tools") or {}).items():
            cfg = cfg or {}
            tools[name] = ToolPolicy(
                name=name,
                allow=cfg.get("allow", True),
                sensitivity=cfg.get("sensitivity", "low"),
                require_approval=cfg.get("require_approval", False),
                taint_sensitive=cfg.get("taint_sensitive"),
                egress=bool(cfg.get("egress", False)),
                intent_keywords=[k.lower() for k in cfg.get("intent_keywords", [])],
                args=cfg.get("args", {}) or {},
                max_calls=cfg.get("max_calls"),
            )
        return cls(
            tools=tools,
            injection_block_threshold=d.get("injection_block_threshold", 0.8),
            injection_review_threshold=d.get("injection_review_threshold", 0.5),
            default_deny=d.get("default_deny", True),
            redact_types=d.get("redact_types", ["secret", "card", "aadhaar", "pan", "phone"]),
            max_calls_per_session=d.get("max_calls_per_session", 50),
            on_injection=_on_injection(d.get("on_injection", "quarantine")),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "Policy":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    @classmethod
    def default(cls) -> "Policy":
        return cls.from_file(DEFAULT_POLICY_PATH)

    # ---- evaluation ----
    def check_args(self, tp: ToolPolicy, args: dict[str, Any]) -> list[str]:
        problems: list[str] = []
        for name, rule in tp.args.items():
            if name not in args:
                if rule.get("required"):
                    problems.append(f"missing required arg '{name}'")
                continue
            problems += _check_value(name, args[name], rule)
        return problems


# ---------------------------------------------------------------- helpers
def _as_list(v: Any) -> list[Any]:
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _norm_path(s: str) -> str:
    s = s.replace("\\", "/")
    for _ in range(3):  # defeat %2e%2e%2f and double-encoding
        decoded = unquote(s)
        if decoded == s:
            break
        s = decoded
    return posixpath.normpath(s)


def _domains(s: str) -> list[str]:
    emails = [d.lower() for d in EMAIL_RE.findall(s)]
    if emails:
        if s.count("@") != len(emails):
            return ["<malformed-address>"]
        return emails
    if re.match(r"https?://", s, re.I):
        host = urlparse(s).hostname
        return [host.lower()] if host else []
    if "@" not in s and re.fullmatch(r"[\w.-]+\.[a-z]{2,}", s, re.I):
        return [s.lower()]
    return []


def _domain_ok(domain: str, allowed: list[str]) -> bool:
    return any(domain == a.lower() or domain.endswith("." + a.lower()) for a in allowed)


def _check_value(name: str, value: Any, rule: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for s in (str(x) for x in _as_list(value)):
        max_len = rule.get("max_length")
        if max_len and len(s) > max_len:
            out.append(f"arg '{name}' exceeds max_length {max_len}")
        for pat in rule.get("deny_regex", []):
            if re.search(pat, s, re.I):
                out.append(f"arg '{name}' matches denied pattern /{pat}/")
        allow = rule.get("allow_regex")
        if allow and not any(re.search(p, s, re.I) for p in allow):
            out.append(f"arg '{name}' does not match any allowed pattern")
        if "enum" in rule and s not in rule["enum"]:
            out.append(f"arg '{name}' value not in allowed set")
        if "allow_prefixes" in rule:
            n = _norm_path(s)
            prefixes = [_norm_path(p) for p in rule["allow_prefixes"]]
            if not any(n == p or n.startswith(p + "/") for p in prefixes):
                out.append(f"arg '{name}' path '{n}' is outside allowed prefixes")
        if "allowed_domains" in rule:
            doms = _domains(s)
            if not doms:
                out.append(f"arg '{name}' has no verifiable domain")
            for d in doms:
                if not _domain_ok(d, rule["allowed_domains"]):
                    out.append(f"arg '{name}' domain '{d}' is not in the allowlist")
    return out
