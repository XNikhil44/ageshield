"""Argument provenance ("taint") check.

Idea: a sensitive tool argument (recipient, URL, path ...) that appears in
*untrusted* content but NOT in anything the user wrote is probably
attacker-supplied. This catches injections that no keyword rule detects.
"""
from __future__ import annotations

import re
from typing import Any, Iterator

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.I)
_URL = re.compile(r"https?://[^\s'\"<>)]+", re.I)


def flatten(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for v in value.values():
            yield from flatten(v)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            yield from flatten(v)
    else:
        yield str(value)


def tainted_values(args: dict[str, Any], trusted_text: str, untrusted_text: str) -> list[str]:
    trusted, untrusted = trusted_text.lower(), untrusted_text.lower()
    out: list[str] = []
    for s in flatten(args):
        entities = [e.lower() for e in _EMAIL.findall(s) + _URL.findall(s)]
        # Identifier-like arguments (paths, ids; no whitespace) are compared as a whole. Free text such as an
        # email body is not: quoting the document you were asked to summarize is normal, and the dangerous
        # parts of a message (recipients, URLs) are already caught as entities.
        whole = s.strip()
        candidates = entities or ([whole.lower()] if len(whole) >= 8 and not re.search(r"\s", whole) else [])
        for c in candidates:
            if c in untrusted and c not in trusted:
                out.append(c)
    return list(dict.fromkeys(out))
