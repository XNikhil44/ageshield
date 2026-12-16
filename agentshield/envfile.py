"""Tiny `.env` loader (no dependency). Real environment variables always win over the file."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ALLOWED_PREFIXES = ("GROQ_", "GEMINI_", "AGENTSHIELD_")      # only our own settings are ever loaded


def load_env(path: Optional[str | Path] = None) -> list[str]:
    """Read KEY=VALUE lines from `.env` in the current directory (or `path`); return the names that were set."""
    p = Path(path) if path else Path.cwd() / ".env"
    if not p.is_file():
        return []
    loaded = []
    for raw in p.read_text(encoding="utf-8-sig").splitlines():      # utf-8-sig: Notepad on Windows may add a BOM
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].lstrip()
        name, _, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if name.startswith(ALLOWED_PREFIXES) and value and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded
