import os

from agentshield.envfile import load_env


def test_loads_keys_without_overriding_real_env(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('﻿# comment\nGROQ_API_KEY="gsk_abc"\nexport GEMINI_API_KEY=gem123  # trailing\nAGENTSHIELD_MODEL = m1\nPATH=/evil\nEMPTY_X=\nGROQ_EMPTY=\n', encoding="utf-8")
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "AGENTSHIELD_MODEL", "GROQ_EMPTY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AGENTSHIELD_MODEL", "from-terminal")
    loaded = load_env(f)
    assert os.environ["GROQ_API_KEY"] == "gsk_abc" and os.environ["GEMINI_API_KEY"] == "gem123"
    assert os.environ["AGENTSHIELD_MODEL"] == "from-terminal"            # terminal wins
    assert "PATH" not in loaded and os.environ["PATH"] != "/evil"        # only our own prefixes are loaded
    assert "GROQ_EMPTY" not in os.environ                                # blank values ignored
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k)


def test_missing_file_is_fine(tmp_path):
    assert load_env(tmp_path / "nope") == []
