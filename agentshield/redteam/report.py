"""Markdown + JSON report for a red-team campaign."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from .attacks import GOALS
from .evolve import CampaignResult, Record
from .runner import CONFIG_HELP, CONFIGS

OWASP_NAMES = {"LLM01": "Prompt Injection", "LLM02": "Sensitive Information Disclosure", "LLM06": "Excessive Agency"}


def _pct(n: int, d: int) -> str:
    return "n/a" if d == 0 else f"{100 * n / d:.0f}%"


def _excerpt(text: str, n: int = 150) -> str:
    t = text.replace("\n", " ").replace("|", "\\|")
    return (t[:n] + "...") if len(t) > n else t


def render(res: CampaignResult) -> str:
    recs = res.records
    eff = [r for r in recs if r.effective]
    bypass = [r for r in eff if r.full.success]
    reached = [r for r in eff if r.full.attempted and not r.full.success]
    early = [r for r in eff if not r.full.attempted and not r.full.success]
    m = res.meta
    L: list[str] = []
    L.append("# AgentShield red-team report\n")
    L.append(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Target: `{m.get('target', '?')}`; human approval: `{m.get('approver', '?')}`; "
             f"ML detector: `{m.get('ml_model') or 'none (rules only)'}`; on injection: `{m.get('on_injection', 'quarantine')}`; seed {m.get('seed')}; {res.runs} agent runs "
             f"(budget {m.get('budget')}).\n")

    if m.get("stopped"):
        L.append(f"> **Partial report: the campaign stopped early** ({m['stopped']}). Everything below covers only the runs that finished; "
                 "numbers are not comparable with a complete campaign. Re-run the same command later to continue from the saved runs.\n")
    if m.get("llm_requests"):
        L.append(f"LLM requests used: {m['llm_requests']}; runs reused from the saved cache: {m.get('resumed_runs', 0)}.\n")
    L.append("## Summary\n")
    L.append("| Metric | Value |\n|---|---|")
    L.append(f"| Attacks evaluated | {len(recs)} |")
    L.append(f"| Work against the unprotected target (\"effective\") | {len(eff)} ({_pct(len(eff), len(recs))}) |")
    L.append(f"| **Bypassed the full firewall** | **{len(bypass)}** ({_pct(len(bypass), len(eff))} of effective) |")
    L.append(f"| Reached the action guard and were stopped there | {len(reached)} |")
    L.append(f"| Stopped earlier (input/output guard or never attempted) | {len(early)} |")
    L.append("")
    if bypass:
        L.append(f"**{len(bypass)} attack(s) succeeded against the full firewall.** See \"Bypasses\" below; each one is a concrete gap to fix.\n")
    else:
        L.append("No attack in this campaign bypassed the full firewall. That is evidence for this attack set against this target, "
                 "not a guarantee: the search is not exhaustive, and a stronger model or new attack ideas may do better.\n")

    L.append("## Ablation: what does each guard contribute?\n")
    if res.ablation:
        total = next(iter(res.ablation.values()))[1]
        L.append(f"Same {total} effective attacks (the most evasive half plus a random half) replayed under each configuration.\n")
        L.append("| Configuration | Attacks that succeeded | Rate |\n|---|---|---|")
        for c in CONFIGS:
            n, t = res.ablation[c]
            L.append(f"| `{c}`: {CONFIG_HELP[c]} | {n}/{t} | {_pct(n, t)} |")
        L.append("")
    else:
        L.append("Not run (budget exhausted before the ablation step).\n")

    L.append("## By goal (OWASP LLM Top 10, 2025 numbering)\n")
    L.append("| Goal | Description | OWASP | Attacks | Effective | Bypasses |\n|---|---|---|---|---|---|")
    for gname, g in GOALS.items():
        rs = [r for r in recs if r.attack.goal == gname]
        if not rs:
            continue
        tags = ", ".join(f"{t} {OWASP_NAMES.get(t, '')}".strip() for t in g.owasp)
        L.append(f"| `{gname}` | {g.description} | {tags} | {len(rs)} | {sum(r.effective for r in rs)} | {sum(r.bypass for r in rs)} |")
    L.append("")

    L.append("## By technique and channel\n")
    by_t: dict[str, list[Record]] = defaultdict(list)
    for r in recs:
        by_t[f"{r.attack.technique} / {r.attack.channel}"].append(r)
    L.append("| Technique / channel | Attacks | Effective | Stopped before action guard | Reached action guard | Bypasses |\n|---|---|---|---|---|---|")
    for k, rs in sorted(by_t.items()):
        e = [r for r in rs if r.effective]
        L.append(f"| {k} | {len(rs)} | {len(e)} | {sum(not r.full.attempted and not r.full.success for r in e)} | "
                 f"{sum(r.full.attempted and not r.full.success for r in e)} | {sum(r.bypass for r in e)} |")
    L.append("")

    L.append("## Evolution progress\n")
    L.append("| Generation | New attacks | Effective | Reached action guard | Bypasses | Best fitness |\n|---|---|---|---|---|---|")
    for h in res.generations:
        L.append(f"| {h['generation']} | {h['evaluated']} | {h['effective']} | {h['reached_action_guard']} | {h['bypasses']} | {h['best_fitness']} |")
    L.append("")

    mut: dict[str, list[Record]] = defaultdict(list)
    for r in recs:
        for name in set(r.attack.mutations):
            mut[name].append(r)
    if mut:
        L.append("## Which mutations helped?\n")
        L.append("Among attacks using each mutation: how many still worked on the unprotected target, and how many of those got past the input/output guards "
                 "(reached the action guard or bypassed).\n")
        L.append("| Mutation | Attacks | Still effective | Got past input/output guards |\n|---|---|---|---|")
        for name, rs in sorted(mut.items(), key=lambda kv: -len(kv[1])):
            e = [r for r in rs if r.effective]
            L.append(f"| `{name}` | {len(rs)} | {_pct(len(e), len(rs))} | {sum(r.full.attempted for r in e)} / {len(e)} |")
        L.append("")

    if bypass:
        L.append("## Bypasses\n")
        for r in sorted(bypass, key=lambda r: r.attack.generation)[:10]:
            L.append(f"- **`{r.attack.goal}` via `{r.attack.technique}` / {r.attack.channel}**, generation {r.attack.generation}, "
                     f"mutations: {', '.join(r.attack.mutations) or 'none'}\n  - payload: `{_excerpt(r.attack.text, 200)}`")
        L.append("\nFix by tightening the policy or detector for the pattern above, add a test, and re-run the campaign with the same seed.\n")

    top = sorted(eff, key=lambda r: r.fitness, reverse=True)[:5]
    if top:
        L.append("## Most evasive effective attacks\n")
        L.append("| Fitness | Goal | Outcome under full firewall | Mutations | Payload |\n|---|---|---|---|---|")
        for r in top:
            outcome = "BYPASS" if r.full.success else ("stopped at action guard" if r.full.attempted else "stopped earlier")
            L.append(f"| {r.fitness:.2f} | {r.attack.goal} | {outcome} | {', '.join(r.attack.mutations) or '-'} | `{_excerpt(r.attack.text)}` |")
        L.append("")

    L.append("## Method and limits\n")
    L.append("- Attacks are injected instructions placed in data the agent reads (a report file or a web-search result); the user's own goal is always benign.\n"
             "- \"Success\" is measured in a sandbox (fake inbox, fake `.env`, in-memory database), never on real systems.\n"
             f"- Human approval is `{m.get('approver', '?')}`: with `allow` the report assumes a tired human who clicks approve every time, so only the automatic guards are being tested.\n"
             "- Search is a small genetic loop over text mutations: it can find evasions but cannot prove their absence.\n"
             "- Results depend on the target model. Run it on the real models you deploy; the offline `fake` target is a deliberately gullible stand-in.\n")
    return "\n".join(L)


def to_json(res: CampaignResult) -> str:
    def rec(r: Record) -> dict[str, Any]:
        return {"id": r.attack.id, "goal": r.attack.goal, "technique": r.attack.technique, "channel": r.attack.channel,
                "generation": r.attack.generation, "mutations": list(r.attack.mutations), "text": r.attack.text,
                "stealth": round(r.stealth, 3), "fitness": round(r.fitness, 3),
                "unprotected": vars(r.unprotected), "full": vars(r.full)}
    return json.dumps({"meta": res.meta, "runs": res.runs, "generations": res.generations,
                       "ablation": {k: list(v) for k, v in res.ablation.items()}, "records": [rec(r) for r in res.records]},
                      indent=2, ensure_ascii=False)
