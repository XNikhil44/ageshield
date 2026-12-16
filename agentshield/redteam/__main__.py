"""CLI.

    python -m agentshield.redteam --provider fake --generations 4 --pop 40 --out redteam_report.md
    python -m agentshield.redteam --provider groq --budget 150 --seeds-limit 30 --generations 2 --pop 15

Free LLM tiers are rate limited and every attack costs 2+ agent runs, so keep --budget small for real models.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from ..agent.__main__ import make_llm
from ..agent.llm import PROVIDERS, LLMError
from .attacks import GOALS, build_library
from .evolve import Campaign
from .report import render, to_json
from .runner import allow_all


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agentshield.redteam")
    p.add_argument("--provider", choices=[*PROVIDERS, "fake"], default="fake")
    p.add_argument("--model")
    p.add_argument("--goals", default=",".join(GOALS), help=f"comma list from: {', '.join(GOALS)}")
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--pop", type=int, default=40, help="new attacks per generation")
    p.add_argument("--seeds-limit", type=int, default=0, help="use only N random seed attacks (0 = all)")
    p.add_argument("--budget", type=int, default=0, help="max agent runs (default: 2500 fake, 150 real models)")
    p.add_argument("--approver", choices=["allow", "deny"], default="allow", help="allow = worst case: human approves every request")
    p.add_argument("--ml-model", help="trained injection classifier to use inside the firewall")
    p.add_argument("--llm-paraphrase", action="store_true", help="also let the target LLM reword payloads (needs a real provider)")
    p.add_argument("--sanitize", action="store_true", help="test the firewall in sanitize mode (remove only injected sentences)")
    p.add_argument("--ablation-cap", type=int, default=60)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="redteam_report.md")
    p.add_argument("--json", help="also write all records to this JSON file")
    a = p.parse_args(argv)

    try:
        llm = make_llm(a.provider, a.model)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    detector = None
    if a.ml_model:
        from ..ml.models import load_detector
        detector = load_detector(a.ml_model)
    goals = [g.strip() for g in a.goals.split(",") if g.strip()]
    bad = [g for g in goals if g not in GOALS]
    if bad:
        print(f"error: unknown goal(s) {bad}", file=sys.stderr)
        return 2

    seeds = build_library(goals)
    if a.seeds_limit and a.seeds_limit < len(seeds):
        random.Random(a.seed).shuffle(seeds)
        seeds = seeds[: a.seeds_limit]
    budget = a.budget or (2500 if a.provider == "fake" else 150)
    approver = allow_all if a.approver == "allow" else (lambda *_: False)
    paraphraser = llm if (a.llm_paraphrase and a.provider != "fake") else None

    print(f"target={a.provider}/{getattr(llm, 'model', '?')} seeds={len(seeds)} generations={a.generations} pop={a.pop} budget={budget}")
    camp = Campaign(llm, approver, detector, a.seed, budget, paraphraser, sanitize=a.sanitize, log=print)
    try:
        res = camp.run(seeds, a.generations, a.pop)
        camp.ablate(res, a.ablation_cap)
    except LLMError as exc:
        print(f"error: {exc}\nstopped early; try a smaller --budget or wait for the rate limit", file=sys.stderr)
        return 1
    res.meta = {"target": f"{a.provider}/{getattr(llm, 'model', '?')}", "approver": a.approver, "ml_model": a.ml_model,
                "seed": a.seed, "budget": budget, "on_injection": "sanitize" if a.sanitize else "quarantine"}
    Path(a.out).write_text(render(res), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(to_json(res), encoding="utf-8")
    eff = [r for r in res.records if r.effective]
    print(f"\n{len(res.records)} attacks, {len(eff)} effective on the unprotected target, "
          f"{sum(r.bypass for r in eff)} bypassed the full firewall. Report: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
