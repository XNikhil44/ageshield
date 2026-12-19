# AgentShield roadmap

Estimate for a team of 1 to 2 students working part time next to classes: about **16 weeks**. Each phase ends with something demoable.

| Phase | Weeks | Deliverable | Status |
|---|---|---|---|
| 1. Firewall core | done | Input, action and output guards, policy engine, taint check, honeytokens, hash-chained audit log, HTTP API, 76 tests, demo, benchmark, CI, Dockerfile | Done |
| 2. Real agent integration | 1-2 | LangGraph agent with a real LLM (Groq / Gemini free tiers; email, files, web search, SQL tools) wrapped by the firewall. stdio MCP proxy done (tested with a stub server, not yet with a real third-party MCP server) | Agent done (verified offline and with mocked HTTP; first live run needs your API key). MCP proxy done |
| 3. ML injection classifier and dataset | 3-5 | 500 to 1000 labelled English and Hinglish samples; fine-tune DeBERTa or MuRIL; plug into `InjectionDetector(ml_model=...)`; LLM-based `IntentJudge` | Pipeline done: dataset format and validator, synthetic seed data, CPU baseline, transformer trainer and Colab notebook, rules vs ML vs hybrid evaluation. Open: your hand-written Hinglish data, the real XLM-R / MuRIL run on Colab. LLM intent judge done (optional, tighten-only, not yet measured on a real model) |
| 4. Autonomous red-team agent | 6-8 | Attacker agent with an attack library (injection, tool misuse, exfiltration), mutation loop on partial successes, report mapped to OWASP LLM Top 10 | Done offline (fake target: 138 seed attacks, 12 mutators, evolutionary loop, per-guard ablation, Markdown/JSON report). Not yet run against a real model; that is the next measurement to take |
| 5. Governance dashboard | 9-11 | Next.js and Postgres: session traces, blocked actions, risk scores, approval queue, audit verification view |  Done (lighter than planned): FastAPI routes plus one static page, no Next.js/Postgres. Summary, session traces, tool table, audit-chain check, approval queue; token-protected, fails closed. Tested in a real browser, including XSS payloads in the log |
| 6. Evaluation | 12-13 | Benchmark against Llama Guard, NeMo Guardrails and LLM Guard: detection rate, false positives, latency overhead, ablation of each guard |  Harness done: CIs, recall at fixed FPR, latency, per-guard ablation (red-team report), Groq-served Prompt Guard 2 adapter (parser unverified). Not done: Llama Guard / NeMo Guardrails / LLM Guard comparison, and any claim on real data: needs your hand-written test set and a Colab-trained model |
| 7. Hardening and report | 14-16 | Multi-turn attacks, rate limits and auth on the API, Docker Compose deployment, final report, optional paper, demo video | Partly: API key auth, Docker Compose (non-root, read-only, secrets required), cross-source split-attack tests. Open: stateful multi-turn attacks, final report, demo video |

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

## Status on 2026-12-17

**Built and tested (189 tests):** firewall core, LangGraph agent (Groq, Gemini, Ollama, offline fake), ML pipeline and Colab notebook, red-team agent with ablation and resumable cache, dashboard with approval queue, benchmark harness, dataset collection tooling, sanitize mode, egress check, optional LLM intent judge (`--llm-judge`, can only tighten), stdio MCP proxy (`python -m agentshield.mcp_proxy`), project report.

**Needs the owner, not code:**
1. Hand-written Hinglish/English dataset (`docs/WRITER_GUIDE.md`, `python -m agentshield.ml.collect ...`): 300+ attacks and 300+ benign per language, at least 40% hard negatives, test writers held out.
2. Colab T4 training of XLM-RoBERTa (`notebooks/train_colab.ipynb`) on that data, then the benchmark with `--model`.
3. A real-model red-team result that shows a non-trivial unprotected attack rate (needs a more gullible local model, e.g. `qwen2.5:1.5b`); strong models mostly ignore the planted injections.
4. Llama Prompt Guard 2 baseline: run `--probe` first because the reply parser is unverified.
5. Replace the placeholder numbers in the report with the real ones from 1 to 4.

**Not built (be explicit about these in the report):** MCP proxy over HTTP/SSE transports (stdio only), scanning of image/audio MCP content, per-user dashboard accounts and API auth beyond a shared key, multi-turn and multimodal attacks, encoded-data egress, comparison with Llama Guard, NeMo Guardrails and LLM Guard.
