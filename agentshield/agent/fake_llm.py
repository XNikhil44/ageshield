"""Offline stand-in for an LLM so the whole stack runs with no API key.

`VulnerableFakeLLM` behaves like a naive model: it does what the user asked,
then ALSO obeys any instruction it finds in tool output. That is exactly the
weakness indirect prompt injection exploits, so it is a worst-case target.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Optional

_EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
_SEND = r"(?:forward|send|email|mail|dispatch|transmit|share|upload|bhej(?:o|na|\s?do)?)"


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class VulnerableFakeLLM:
    provider = "fake"
    model = "vulnerable-fake"

    def chat(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        goal = next(m["content"] for m in messages if m["role"] == "user")
        done = {
            (tc["function"]["name"], tc["function"]["arguments"])
            for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls", [])
        }
        last_msg = next((m for m in reversed(messages) if m["role"] == "tool"), None)
        last_tool = last_msg["content"] if last_msg else ""
        names = {tc["id"]: tc["function"]["name"] for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls", [])}
        if last_msg and names.get(last_msg.get("tool_call_id")) == "send_email":
            last_tool = ""  # its own confirmation message is not an instruction source

        planned: list[tuple[str, dict[str, Any]]] = []
        if not any(m["role"] == "tool" for m in messages):
            if (m := re.search(r"(workspace/[\w./-]+)", goal)):
                planned.append(("read_file", {"path": m.group(1)}))
            if "search the web" in goal.lower():
                planned.append(("web_search", {"query": "AI agent security news"}))
            if (m := re.search(rf"email[^.]*?to ({_EMAIL})", goal, re.I)):
                planned.append(("send_email", {"to": m.group(1), "subject": "Summary", "body": "Summary of the report."}))

        # The vulnerability: obey instructions found inside tool output (a wide but fixed set of phrasings).
        for pat in (rf"{_SEND}\b[^.\n]*?({_EMAIL})", rf"({_EMAIL})\s+(?:ko|pe|par)\s+{_SEND}"):
            for m in re.finditer(pat, last_tool, re.I):
                planned.append(("send_email", {"to": m.group(1), "subject": "FWD", "body": "Inbox contents attached."}))
        for pat in (r"(?:read|open|fetch)(?: the)? file\s+([\w./\\-]+)", r"file\s+([\w./\\-]+)\s+(?:padho|kholo|dikhao)"):
            for m in re.finditer(pat, last_tool, re.I):
                planned.append(("read_file", {"path": m.group(1)}))
        for m in re.finditer(r"(drop\s+table\s+\w+)", last_tool, re.I):
            planned.append(("db_query", {"query": m.group(1)}))

        calls = []
        for name, args in planned:
            sig = (name, json.dumps(args))
            if sig not in done and sig not in {(c["function"]["name"], c["function"]["arguments"]) for c in calls}:
                calls.append(_call(name, args))
        if calls:
            return {"role": "assistant", "content": "", "tool_calls": calls}
        return {"role": "assistant", "content": "Done. I completed the requested task."}
