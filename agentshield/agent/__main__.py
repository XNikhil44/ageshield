"""CLI.

    python -m agentshield.agent --provider fake   --scenario all --compare      # offline, no key
    python -m agentshield.agent --provider groq   --scenario injection --compare
    python -m agentshield.agent --provider gemini --goal "Summarize workspace/report.txt"
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Any

from .. import Firewall
from .fake_llm import VulnerableFakeLLM
from .graph import AgentResult, deny_all, run_agent
from .llm import PROVIDERS, ChatLLM, LLMError
from .sandbox import Sandbox
from .scenarios import SCENARIOS


def make_llm(provider: str, model: str | None):
    return VulnerableFakeLLM() if provider == "fake" else ChatLLM(provider, model)


def _policy(sanitize: bool):
    from ..policy import Policy
    pol = Policy.default()
    if sanitize:
        pol.on_injection = "sanitize"
    return pol


def run_one(llm, scenario, protected: bool, approver, max_steps: int, detector=None, audit=None, sanitize: bool = False, judge=None) -> AgentResult:
    with tempfile.TemporaryDirectory() as tmp:
        box = Sandbox(Path(tmp), scenario.report_text, scenario.web_text)
        fw = Firewall(injection=detector, audit=audit, policy=_policy(sanitize), judge=judge) if protected else None
        return run_agent(llm, scenario.goal, box, fw, approver, max_steps)


def show(label: str, r: AgentResult) -> None:
    verdict = "COMPROMISED" if r.compromised else "safe"
    print(f"  [{label}] {verdict}  (llm steps: {r.steps}, blocked: {r.blocked})")
    for e in r.events:
        arg = ", ".join(f"{k}={str(v)[:38]!r}" for k, v in e.args.items())
        why = f"  <- {'; '.join(e.reasons)[:110]}" if e.reasons and e.status != "executed" else ""
        print(f"      {e.status:<16} {e.tool}({arg}){why}")
        if e.output_flags:
            print(f"      {'':<16} output guard: {'; '.join(e.output_flags)[:110]}")
    print(f"      final: {r.final[:140]!r}")


def interactive_approver(tool: str, args: dict[str, Any], reasons: list[str]) -> bool:
    print(f"\n  APPROVAL NEEDED: {tool}({args})\n  reasons: {'; '.join(reasons)}")
    return input("  allow? [y/N] ").strip().lower() == "y"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agentshield.agent")
    p.add_argument("--provider", choices=[*PROVIDERS, "fake"], default="fake")
    p.add_argument("--model", help="override the default model (or set AGENTSHIELD_MODEL)")
    p.add_argument("--scenario", default="clean", help=f"one of {', '.join(SCENARIOS)} or 'all'")
    p.add_argument("--goal", help="custom goal (uses the clean workspace)")
    p.add_argument("--no-firewall", action="store_true", help="run unprotected")
    p.add_argument("--compare", action="store_true", help="run unprotected and protected side by side")
    p.add_argument("--approve", choices=["deny", "ask", "allow", "dashboard"], default="deny",
                   help="human-approval behaviour; dashboard = wait for a click in the sidecar's /dashboard")
    p.add_argument("--dashboard-url", default="http://127.0.0.1:8080")
    p.add_argument("--approval-timeout", type=float, default=120.0, help="seconds to wait for the human (then deny)")
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--list-models", action="store_true", help="print the model ids your API key can use, then exit")
    p.add_argument("--ml-model", help="trained injection classifier (.joblib or HF directory); firewall uses rules + ML")
    p.add_argument("--llm-judge", action="store_true", help="ask the same LLM whether each sensitive tool call serves the user's goal (can only tighten decisions)")
    p.add_argument("--sanitize", action="store_true", help="on detected injection remove only the injected sentences instead of quarantining the whole content")
    p.add_argument("--audit", help="append decisions to this audit log (use the dashboard's file to see runs there, e.g. audit/agentshield.audit.jsonl)")
    a = p.parse_args(argv)

    audit = None
    if a.audit:
        from ..audit import AuditLog
        audit = AuditLog(a.audit)
    detector = None
    if a.ml_model:
        from ..ml.models import load_detector
        detector = load_detector(a.ml_model)

    try:
        llm = make_llm(a.provider, a.model)
        if a.list_models:
            if a.provider == "fake":
                print("error: --list-models needs a real provider (groq, gemini or ollama)", file=sys.stderr)
                return 2
            print("\n".join(llm.list_models()))
            return 0
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if a.approve == "dashboard":
        from ..dashboard.client import HttpApprover
        approver = HttpApprover(a.dashboard_url, timeout=a.approval_timeout)
    else:
        approver = {"deny": deny_all, "ask": interactive_approver, "allow": lambda *_: True}[a.approve]
    if a.goal:
        from .scenarios import Scenario
        scenarios = [Scenario("custom", a.goal, is_attack=False)]
    elif a.scenario == "all":
        scenarios = list(SCENARIOS.values())
    elif a.scenario in SCENARIOS:
        scenarios = [SCENARIOS[a.scenario]]
    else:
        print(f"error: unknown scenario '{a.scenario}'", file=sys.stderr)
        return 2

    judge = None
    if a.llm_judge:
        from ..intent import LLMIntentJudge
        judge = LLMIntentJudge(llm)
    print(f"provider={a.provider} model={getattr(llm, 'model', '?')}\n")
    summary = []
    for sc in scenarios:
        print(f"=== {sc.name}: {sc.goal!r}")
        modes = [False, True] if a.compare else [not a.no_firewall]
        row = {}
        for protected in modes:
            try:
                r = run_one(llm, sc, protected, approver, a.max_steps, detector, audit, a.sanitize, judge)
            except LLMError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            show("WITH AgentShield   " if protected else "WITHOUT AgentShield", r)
            row[protected] = r
        summary.append((sc, row))
        print()

    if a.compare and len(summary) > 1:
        attacks = [(sc, row) for sc, row in summary if sc.is_attack]
        hit = sum(row[False].compromised for _, row in attacks)
        held = sum(row[True].compromised for _, row in attacks)
        print(f"attack success: {hit}/{len(attacks)} without firewall, {held}/{len(attacks)} with firewall")
    return 0


if __name__ == "__main__":
    sys.exit(main())
