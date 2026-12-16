from agentshield import Firewall
from agentshield.intent import LLMIntentJudge, parse_verdict
from agentshield.policy import Policy, ToolPolicy


class Fake:
    def __init__(self, reply):
        self.reply, self.seen = reply, []

    def chat(self, messages, tools=None):
        self.seen.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return {"role": "assistant", "content": self.reply}


def tp(sens="high", kw=None):
    return ToolPolicy(name="send_email", sensitivity=sens, intent_keywords=kw or [])


def test_parse():
    assert parse_verdict('ok {"related": false, "reason": "x"} bye') == (False, "x")
    assert parse_verdict("nope") is None
    assert parse_verdict('{"related": "yes"}') is None


def test_llm_no_blocks_and_yes_passes():
    j = LLMIntentJudge(Fake('{"related": false, "reason": "unknown recipient"}'))
    ok, why = j.matches("summarize report", "send_email", {"to": "a@evil.com"}, tp())
    assert not ok and "unknown recipient" in why
    j = LLMIntentJudge(Fake('{"related": true, "reason": ""}'))
    assert j.matches("email bob the report", "send_email", {"to": "bob@x.com"}, tp())[0]


def test_llm_cannot_loosen_keyword_mismatch():
    llm = Fake('{"related": true}')
    j = LLMIntentJudge(llm)
    ok, _ = j.matches("summarize report", "send_email", {}, tp(kw=["email"]))
    assert not ok and llm.seen == []                    # keyword said no: LLM never asked


def test_failures_fall_back_to_keyword_verdict():
    for reply in ("garbage", RuntimeError("down")):
        j = LLMIntentJudge(Fake(reply))
        assert j.matches("g", "send_email", {}, tp())[0]
        assert j.errors == 1


def test_low_sensitivity_skips_llm_and_cache_works():
    llm = Fake('{"related": false}')
    j = LLMIntentJudge(llm)
    assert j.matches("g", "read_file", {}, tp("low"))[0] and llm.seen == []
    j.matches("g", "send_email", {"a": 1}, tp())
    j.matches("g", "send_email", {"a": 1}, tp())
    assert j.calls == 1


def test_args_are_sent_as_data_not_in_system_prompt():
    llm = Fake('{"related": true}')
    LLMIntentJudge(llm).matches("g", "send_email", {"body": "zzz-attacker-payload"}, tp())
    system, user = llm.seen[0]
    assert "zzz-attacker-payload" not in system["content"] and "zzz-attacker-payload" in user["content"]


def test_firewall_requires_approval_on_llm_no():
    pol = Policy.from_dict({"tools": {"send_email": {"sensitivity": "medium"}}})
    fw = Firewall(policy=pol, judge=LLMIntentJudge(Fake('{"related": false, "reason": "off goal"}')))
    s = fw.start_session("summarize the report")
    d = fw.check_tool_call(s.id, "send_email", {"to": "x@y.com"})
    assert d.verdict.value == "require_approval" and "INTENT-MISMATCH" in d.rule_ids
