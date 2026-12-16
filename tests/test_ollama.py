import httpx
import pytest

from agentshield.agent.llm import PROVIDERS, ChatLLM, LLMError


def llm(handler):
    return ChatLLM("ollama", client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda s: None)


def test_ollama_needs_no_key_and_defaults_to_local_url(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    seen = {}

    def handler(req):
        seen["url"], seen["auth"] = str(req.url), req.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    out = llm(handler).chat([{"role": "user", "content": "x"}])
    assert out["content"] == "hi" and seen["url"].startswith("http://localhost:11434/v1/chat/completions")
    assert "ollama" in PROVIDERS


def test_ollama_not_running_gives_actionable_error_without_retries():
    calls = []

    def handler(req):
        calls.append(1)
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError) as e:
        llm(handler).chat([{"role": "user", "content": "x"}])
    assert "ollama serve" in str(e.value) and "ollama pull" in str(e.value) and len(calls) == 1


def test_ollama_missing_model_and_no_tool_support_hints():
    with pytest.raises(LLMError) as e:
        llm(lambda r: httpx.Response(404, text='{"error":{"message":"model \\"x\\" not found"}}')).chat([])
    assert "ollama pull" in str(e.value)
    with pytest.raises(LLMError) as e:
        llm(lambda r: httpx.Response(400, text='{"error":"registry.ollama.ai/library/gemma does not support tools"}')).chat([])
    assert "no tool support" in str(e.value)
