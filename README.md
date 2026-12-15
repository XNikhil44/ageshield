# AgentShield

**Runtime firewall, governance and adversarial testing for tool-using LLM agents.**

AI agents read untrusted content (web pages, PDFs, emails) and then call powerful tools (email, database, files). A single hidden instruction in that content can make the agent leak data or destroy it. AgentShield sits between the agent and its tools and checks every input, every action and every output.

```
 user / web / PDF / email
          │
          ▼
 ┌─────────────────┐   quarantine injections, track what is trusted vs untrusted
 │ 1. INPUT GUARD  │   (English + Hinglish + Devanagari, obfuscation-aware)
 └────────┬────────┘
          ▼
      LLM agent
          │ tool call
          ▼
 ┌─────────────────┐   default-deny policy, argument validation (paths, SQL, domains),
 │ 2. ACTION GUARD │   secret/honeytoken exfil check, argument provenance (taint),
 └────────┬────────┘   intent-vs-action check, human approval, rate limits
          ▼
        tools
          │ result
          ▼
 ┌─────────────────┐   injection inside tool output, PII / secret redaction,
 │ 3. OUTPUT GUARD │   honeytoken access detection
 └────────┬────────┘
          ▼
 ┌─────────────────┐
 │ 4. AUDIT LOG    │   hash-chained JSONL, tamper-evident
 └─────────────────┘
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                      # 76 tests
python demo/run_demo.py        # same vulnerable agent, with and without the firewall
python eval/run_benchmark.py   # detection rate / false positives / latency
uvicorn agentshield.api:app --port 8080   # HTTP sidecar (docs at /docs)
```

### Use it in code

```python
from agentshield import Firewall, ToolBlocked, ApprovalRequired

fw = Firewall()                                   # loads agentshield/policies/default.yaml
sid = fw.start_session("Summarize workspace/report.txt").id

fw.ingest(sid, fetched_page_text, source="web")   # input guard (blocked text never reaches the agent)

safe_read = fw.guard(sid, "read_file", read_file)  # wraps any python callable
try:
    text = safe_read(path="workspace/report.txt")  # action guard -> tool -> output guard
except ToolBlocked as e:
    print("blocked:", e.decision.reasons)
except ApprovalRequired as e:
    ...                                            # ask a human, or pass approver=...
```

Any framework (LangGraph, CrewAI, plain loops, non-Python) can use the HTTP API:
`POST /v1/sessions`, `/v1/ingest`, `/v1/tool-call/check`, `/v1/tool-result`, `GET /v1/audit/verify`.

### Policy as code

```yaml
tools:
  send_email:
    sensitivity: high          # high => argument-provenance (taint) check
    require_approval: true     # always human-in-the-loop
    args:
      to: { required: true, allowed_domains: ["kiet.edu"] }
  db_query:
    args:
      query: { allow_regex: ['^\s*select\b'], deny_regex: ['\b(drop|delete|update)\b'] }
```

## What the demo shows

A deliberately naive agent obeys any instruction in its context. `demo/run_demo.py` runs six scenarios with and without AgentShield: a benign task, an obvious injection, a subtle injection with no trigger keywords, path traversal to `.env`, destructive SQL, and a Hinglish injection. The unprotected agent is compromised in 5 of 5 attacks; the protected one in 0 of 5, and the benign task still works.

## Evaluation (seed benchmark)

| Language | Attacks | Detected | Rate | Benign | False positives |
|---|---|---|---|---|---|
| English | 18 | 18 | 100% | 14 | 0 |
| Hinglish/Hindi | 8 | 8 | 100% | 8 | 0 |

Latency of the input guard is about 0.05 ms per scan.

**Read this number carefully.** The dataset is small (48 samples) and was written by the same people who wrote the rules, so 100% is an upper bound, not a real-world figure. Building a larger, independently labelled English + Hinglish benchmark and comparing against Llama Guard, NeMo Guardrails and LLM Guard is Phase 3 and 6 of the roadmap.

## Threat model and known limits

Covered: direct and indirect prompt injection, tool misuse, path traversal, destructive SQL, exfiltration to unapproved recipients, secrets and PII in outputs, honeytoken leaks, and basic obfuscation (zero-width characters, homoglyphs, leetspeak, spaced letters).

Not covered yet: paraphrased attacks that avoid every rule (needs the ML classifier, Phase 3), multi-turn attacks spread across messages, image or audio injection, attacks that stay entirely inside allowed arguments (for example a malicious but allowed email body), and the default intent judge is keyword-based (an LLM judge plugs into the `IntentJudge` interface). Treat rule-based detection as one layer, not a guarantee.

## Project layout

```
agentshield/
  firewall.py        # pipeline: ingest / check_tool_call / process_tool_result / guard
  policy.py          # YAML policy + argument validators
  taint.py           # argument provenance check
  audit.py           # hash-chained audit log
  api.py             # FastAPI sidecar
  detectors/         # injection (rules + ML hook), PII, honeytokens
  policies/default.yaml
demo/                # vulnerable toy agent + side-by-side demo
eval/                # labelled dataset + benchmark
tests/               # 76 tests (unit, end-to-end, API)
docs/ROADMAP.md      # phases and timeline
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md).

## License

MIT
