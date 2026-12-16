"""Tiny OpenAI-compatible chat client with tool calling.

Groq and Gemini both expose OpenAI-compatible `/chat/completions` endpoints,
so one client covers both free tiers. API keys come from environment
variables and are never logged or included in error messages.

    export GROQ_API_KEY=...      # https://console.groq.com/keys
    export GEMINI_API_KEY=...    # https://aistudio.google.com/apikey
"""
from __future__ import annotations

import os
import time
import uuid
from typing import Any, Callable, Optional

import httpx

from ..envfile import load_env

load_env()    # picks up GROQ_API_KEY / GEMINI_API_KEY from a .env file in the working directory

PROVIDERS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-3.8-flash",
    },
    # Local models: no key, no daily limit. Start with `ollama serve` and `ollama pull llama3.1:8b` (a model with tool support).
    "ollama": {
        "base_url": os.getenv("AGENTSHIELD_OLLAMA_URL", "http://localhost:11434/v1"),
        "key_env": "",
        "model": "llama3.1:8b",
    },
}
RETRY_STATUSES = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


class ChatLLM:
    def __init__(
        self,
        provider: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 60.0,
        max_attempts: int = 4,
        client: Optional[httpx.Client] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if provider not in PROVIDERS:
            raise LLMError(f"unknown provider '{provider}' (choose from {sorted(PROVIDERS)})")
        cfg = PROVIDERS[provider]
        self.provider = provider
        self.model = model or os.getenv("AGENTSHIELD_MODEL") or cfg["model"]
        self.base_url = cfg["base_url"].rstrip("/")
        self._key = api_key or (os.getenv(cfg["key_env"]) if cfg["key_env"] else "ollama")
        if provider == "ollama":
            timeout = max(timeout, 300.0)                      # a local model on CPU can be slow
        if not self._key:
            raise LLMError(f"{cfg['key_env']} is not set. Create a free key and `export {cfg['key_env']}=...`")
        self.max_attempts = max_attempts
        self._sleep = sleep
        self._client = client or httpx.Client(timeout=timeout)

    def list_models(self) -> list[str]:
        """Model ids this API key can use (GET /models)."""
        try:
            resp = self._client.get(f"{self.base_url}/models", headers={"Authorization": f"Bearer {self._key}"})
        except httpx.HTTPError as exc:
            raise LLMError(f"network error: {type(exc).__name__}") from exc
        if resp.status_code != 200:
            raise LLMError(f"{self.provider} API error (HTTP {resp.status_code}: {resp.text[:200]})")
        try:
            ids = [m["id"] for m in resp.json()["data"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMError("unexpected response shape from /models") from exc
        return sorted(i.removeprefix("models/") for i in ids)

    def chat(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        url = f"{self.base_url}/chat/completions"

        last = ""
        for attempt in range(self.max_attempts):
            try:
                resp = self._client.post(url, json=payload, headers=headers)
            except httpx.ConnectError as exc:
                if self.provider == "ollama":
                    raise LLMError(f"cannot reach Ollama at {self.base_url}. Start it with `ollama serve` and download a model with "
                                   f"`ollama pull {self.model}`") from exc
                last = f"network error: {type(exc).__name__}"
            except httpx.HTTPError as exc:
                last = f"network error: {type(exc).__name__}"
            else:
                if resp.status_code == 200:
                    return _normalize(resp.json())
                last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in RETRY_STATUSES:
                    hint = ""
                    if self.provider == "ollama" and resp.status_code == 404:
                        hint = f". Hint: download the model first with `ollama pull {self.model}`"
                    elif self.provider == "ollama" and resp.status_code == 400 and "tool" in resp.text.lower():
                        hint = ". Hint: this model has no tool support; try llama3.1:8b or qwen2.5:7b"
                    elif resp.status_code in (400, 404) and "model" in resp.text.lower():
                        hint = f". Hint: run with --list-models to see the models your key can use, then pass --model <id>"
                    raise LLMError(f"{self.provider} API error ({last}){hint}")
                retry_after = resp.headers.get("retry-after")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    self._sleep(min(float(retry_after), 30.0))
                    continue
            self._sleep(min(2.0 ** attempt, 20.0))
        raise LLMError(f"{self.provider} API failed after {self.max_attempts} attempts ({last})")


def _normalize(data: dict[str, Any]) -> dict[str, Any]:
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("unexpected response shape from the API") from exc
    out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        calls.append({
            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",  # some providers omit ids
            "type": "function",
            "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments") or "{}"},
        })
    if calls:
        out["tool_calls"] = calls
    return out
