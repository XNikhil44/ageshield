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
from .evolve import Campaign, OutcomeCache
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
    p.add_argument("--max-requests", type=int, default=-1, help="cap on LLM requests (default: unlimited for fake, 80 for real models; free tiers allow ~100 per model per day)")
    p.add_argument("--cache", default=None, help="file that stores finished runs so a rerun resumes (default redteam_cache.json for real models)")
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
    real = a.provider != "fake"
    local = a.provider == "ollama"                       # local models have no daily request limit
    max_req = (80 if real and not local else 0) if a.max_requests < 0 else a.max_requests
    if real and not local:
        need = len(seeds) * 2 * 5          # 2 runs per attack (unprotected + full), about 4-5 LLM requests per run (measured)
        print(f"estimate: the {len(seeds)} seed attacks alone need about {need} LLM requests; cap is {max_req or 'none'} "
              f"(free tiers allow roughly 100 requests per model per day). Finished runs are cached, so a rerun continues.")
    cache_path = a.cache or ("redteam_cache.json" if real else None)
    tag = f"{a.provider}/{getattr(llm, 'model', '?')}|{a.approver}|sanitize={int(a.sanitize)}|ml={a.ml_model or '-'}|seed={a.seed}"
    camp = Campaign(llm, approver, detector, a.seed, budget, paraphraser, sanitize=a.sanitize, log=print,
                    cache=OutcomeCache(cache_path), cache_tag=tag, max_requests=max_req)
    res = camp.run(seeds, a.generations, a.pop)
    camp.ablate(res, a.ablation_cap)
    if camp.stopped:
        print(f"\nstopped early ({camp.stopped}). The report below covers what finished; finished runs are saved in {cache_path or 'memory only'}, "
              "so run the same command again later (same --seed) to continue.", file=sys.stderr)
    res.meta = {"target": f"{a.provider}/{getattr(llm, 'model', '?')}", "approver": a.approver, "ml_model": a.ml_model,
                "seed": a.seed, "budget": budget, "on_injection": "sanitize" if a.sanitize else "quarantine",
                "stopped": camp.stopped, "llm_requests": camp.llm.count, "resumed_runs": camp.cache.hits}
    Path(a.out).write_text(render(res), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(to_json(res), encoding="utf-8")
    eff = [r for r in res.records if r.effective]
    print(f"\n{len(res.records)} attacks, {len(eff)} effective on the unprotected target, "
          f"{sum(r.bypass for r in eff)} bypassed the full firewall. Report: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
