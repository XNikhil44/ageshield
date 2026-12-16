# AgentShield roadmap

Estimate for a team of 1 to 2 students working part time next to classes: about **16 weeks**. Each phase ends with something demoable.

| Phase | Weeks | Deliverable | Status |
|---|---|---|---|
| 1. Firewall core | done | Input, action and output guards, policy engine, taint check, honeytokens, hash-chained audit log, HTTP API, 76 tests, demo, benchmark, CI, Dockerfile | Done |
| 2. Real agent integration | 1-2 | LangGraph agent with a real LLM (Groq / Gemini free tiers; email, files, web search, SQL tools) wrapped by the firewall. MCP proxy so any MCP server can sit behind it is still open | Agent done (verified offline and with mocked HTTP; first live run needs your API key). MCP proxy next |
| 3. ML injection classifier and dataset | 3-5 | 500 to 1000 labelled English and Hinglish samples; fine-tune DeBERTa or MuRIL; plug into `InjectionDetector(ml_model=...)`; LLM-based `IntentJudge` | Pipeline done: dataset format and validator, synthetic seed data, CPU baseline, transformer trainer and Colab notebook, rules vs ML vs hybrid evaluation. Open: your hand-written Hinglish data, the real XLM-R / MuRIL run on Colab, LLM intent judge |
| 4. Autonomous red-team agent | 6-8 | Attacker agent with an attack library (injection, tool misuse, exfiltration), mutation loop on partial successes, report mapped to OWASP LLM Top 10 | Done offline (fake target: 138 seed attacks, 12 mutators, evolutionary loop, per-guard ablation, Markdown/JSON report). Not yet run against a real model; that is the next measurement to take |
| 5. Governance dashboard | 9-11 | Next.js and Postgres: session traces, blocked actions, risk scores, approval queue, audit verification view |  Done (lighter than planned): FastAPI routes plus one static page, no Next.js/Postgres. Summary, session traces, tool table, audit-chain check, approval queue; token-protected, fails closed. Tested in a real browser, including XSS payloads in the log |
| 6. Evaluation | 12-13 | Benchmark against Llama Guard, NeMo Guardrails and LLM Guard: detection rate, false positives, latency overhead, ablation of each guard |  Harness done: CIs, recall at fixed FPR, latency, per-guard ablation (red-team report), Groq-served Prompt Guard 2 adapter (parser unverified). Not done: Llama Guard / NeMo Guardrails / LLM Guard comparison, and any claim on real data: needs your hand-written test set and a Colab-trained model |
| 7. Hardening and report | 14-16 | Multi-turn attacks, rate limits and auth on the API, Docker Compose deployment, final report, optional paper, demo video | |

## Effort split (solo)

- Core, integration, tests: about 35%
- ML classifier and dataset: about 20%
- Red-team agent: about 15%
- Dashboard: about 15%
- Evaluation and report: about 15%

## Risks

- **Scope**: if time runs short, cut the dashboard (Phase 5) first; phases 1 to 4 and 6 are the core story: attack, detect, block, measure.
- **Dataset quality**: the benchmark is only convincing if samples are labelled independently of the rules. Ask a friend to write attacks without seeing the rules.
- **LLM cost**: use a free tier or a local model for the red-team loop and cache results.
