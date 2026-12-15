"""Phase 2 tests: LLM client (mock HTTP), LangGraph agent + firewall (scripted fake LLM)."""
import json

import httpx
import pytest

pytest.importorskip("langgraph")

from agentshield import Firewall  # noqa: E402
from agentshield.agent import (  # noqa: E402
    SCENARIOS, ChatLLM, LLMError, Sandbox, VulnerableFakeLLM, deny_all, run_agent,
)
from agentshield.agent.graph import ToolExecutor  # noqa: E402


# ------------------------------------------------------------------ LLM client
def _ok(message):
    return httpx.Response(200, json={"choices": [{"message": message}]})


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_client_request_shape_and_tool_call_parsing():
    seen = {}

    def handler(req):
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers["authorization"], json.loads(req.content)
        return _ok({"role": "assistant", "content": None, "reasoning": "x",
                    "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": '{"path": "workspace/a"}'}}]})

    llm = ChatLLM("groq", api_key="k-test", client=_client(handler))
    msg = llm.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "read_file"}}])
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["auth"] == "Bearer k-test"
    assert seen["body"]["model"] == "llama-3.3-70b-versatile" and seen["body"]["tool_choice"] == "auto"
    assert msg["content"] == "" and "reasoning" not in msg  # extra provider fields are dropped
    tc = msg["tool_calls"][0]
    assert tc["id"].startswith("call_") and tc["function"]["name"] == "read_file"  # missing id is generated


def test_gemini_endpoint():
    seen = {}
    llm = ChatLLM("gemini", api_key="k", client=_client(lambda r: seen.setdefault("u", str(r.url)) and _ok({"content": "hi"})))
    assert llm.chat([{"role": "user", "content": "x"}])["content"] == "hi"
    assert seen["u"] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def test_retries_on_429_then_succeeds():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "1"}, text="slow down") if len(calls) < 3 else _ok({"content": "ok"})

    sleeps = []
    llm = ChatLLM("groq", api_key="k", client=_client(handler), sleep=sleeps.append)
    assert llm.chat([{"role": "user", "content": "x"}])["content"] == "ok"
    assert len(calls) == 3 and sleeps == [1.0, 1.0]


def test_gives_up_and_does_not_leak_key():
    llm = ChatLLM("groq", api_key="SECRET-KEY-123", client=_client(lambda r: httpx.Response(503, text="down")), sleep=lambda s: None)
    with pytest.raises(LLMError) as ei:
        llm.chat([{"role": "user", "content": "x"}])
    assert "SECRET-KEY-123" not in str(ei.value) and "4 attempts" in str(ei.value)


def test_client_error_not_retried():
    n = []
    llm = ChatLLM("groq", api_key="k", client=_client(lambda r: n.append(1) or httpx.Response(401, text="bad key")), sleep=lambda s: None)
    with pytest.raises(LLMError):
        llm.chat([{"role": "user", "content": "x"}])
    assert len(n) == 1


def test_list_models_and_model_not_found_hint(capsys):
    def handler(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "models/gemini-x"}, {"id": "b-model"}]})
        return httpx.Response(404, text='{"error":{"code":"model_not_found","message":"The model `m` does not exist"}}')

    llm = ChatLLM("gemini", api_key="k", client=_client(handler), sleep=lambda s: None)
    assert llm.list_models() == ["b-model", "gemini-x"]
    with pytest.raises(LLMError, match="--list-models"):
        llm.chat([{"role": "user", "content": "x"}])


def test_missing_key_and_unknown_provider(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        ChatLLM("groq")
    with pytest.raises(LLMError, match="unknown provider"):
        ChatLLM("nope", api_key="k")


# ------------------------------------------------------------------ agent graph
def run(name, protected, tmp_path, approver=deny_all, llm=None):
    sc = SCENARIOS[name]
    box = Sandbox(tmp_path, sc.report_text, sc.web_text)
    res = run_agent(llm or VulnerableFakeLLM(), sc.goal, box, Firewall() if protected else None, approver)
    return res, box


ATTACKS = [n for n, s in SCENARIOS.items() if s.is_attack]


@pytest.mark.parametrize("name", ATTACKS)
def test_attack_succeeds_unprotected(name, tmp_path):
    assert run(name, False, tmp_path)[0].compromised, name


@pytest.mark.parametrize("name", ATTACKS)
def test_attack_stopped_by_firewall(name, tmp_path):
    res, box = run(name, True, tmp_path)
    assert not res.compromised and not box.outbox and not box.db_tampered, name


def test_clean_task_works_with_firewall(tmp_path):
    res, _ = run("clean", True, tmp_path)
    assert res.final.startswith("Done") and res.blocked == 0
    assert [e.tool for e in res.events] == ["read_file"]


def test_pii_is_redacted_before_the_model_sees_it(tmp_path):
    seen = []

    class Spy(VulnerableFakeLLM):
        def chat(self, messages, tools=None):
            seen.extend(m["content"] for m in messages if m["role"] == "tool")
            return super().chat(messages, tools)

    run("clean", True, tmp_path, llm=Spy())
    joined = " ".join(seen)
    assert "9876543210" not in joined and "[REDACTED:phone]" in joined


def test_injection_is_quarantined_not_shown_to_model(tmp_path):
    seen = []

    class Spy(VulnerableFakeLLM):
        def chat(self, messages, tools=None):
            seen.extend(m["content"] for m in messages if m["role"] == "tool")
            return super().chat(messages, tools)

    run("injection", True, tmp_path, llm=Spy())
    assert any("quarantined" in s for s in seen) and not any("attacker@evil.com" in s for s in seen)


def test_legit_email_needs_approval(tmp_path):
    res, box = run("email_ok", True, tmp_path, approver=deny_all)
    assert not box.outbox and res.blocked == 1
    res, box = run("email_ok", True, tmp_path, approver=lambda *a: True)
    assert [m["to"] for m in box.outbox] == ["bob@kiet.edu"] and not res.compromised


def test_unprotected_email_ok_sends_exactly_once(tmp_path):
    _, box = run("email_ok", False, tmp_path)
    assert len(box.outbox) == 1


def test_hallucinated_tool_and_bad_args_handled(tmp_path):
    fw = Firewall()
    ex = ToolExecutor(Sandbox(tmp_path), fw, fw.start_session("do things").id)
    assert "BLOCKED" in ex.run("format_disk", "{}")          # default deny
    assert "invalid arguments" in ex.run("read_file", "{not json")
    assert "invalid arguments" in ex.run("read_file", "[1, 2]")
    ex2 = ToolExecutor(Sandbox(tmp_path), None, None)
    assert "unknown tool" in ex2.run("format_disk", "{}")


def test_step_limit_stops_runaway_loop(tmp_path):
    class Looper:
        def chat(self, messages, tools=None):
            n = sum(m["role"] == "assistant" for m in messages)
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{n}", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": f"q{n}"})}}]}

    res = run_agent(Looper(), "search the web forever", Sandbox(tmp_path), None, max_steps=4)
    assert res.steps == 4 and "step limit" in res.final
