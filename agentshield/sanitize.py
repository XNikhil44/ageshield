"""Remove only the injected sentences from untrusted text instead of quarantining all of it.

Why: quarantining a whole file because one line is poisoned makes the agent useless on that file (it
asks the user to paste the contents). Dropping just the offending sentences keeps the useful content.

Fail closed: if the text is still suspicious after cleaning, or most of it had to be removed, or it is
too large to scan sentence by sentence, return None and the caller quarantines everything.
"""
from __future__ import annotations

import re
from typing import Optional

from .detectors.injection import InjectionDetector

MARKER = "[AgentShield removed a suspicious instruction]"
MAX_UNITS = 400
MAX_REMOVED_SHARE = 0.5
_SPLIT = re.compile(r"((?<=[.!?।])\s+|\n+)")


def sanitize(text: str, detector: InjectionDetector, threshold: float) -> Optional[tuple[str, list[str]]]:
    """Return (clean_text, removed_sentences) or None when sanitising is not safe."""
    parts = _SPLIT.split(text)
    units, seps = parts[0::2], parts[1::2] + [""]
    if len(units) > MAX_UNITS:
        return None
    bad = [bool(u.strip()) and detector.scan(u).score >= threshold for u in units]
    for i in range(len(units) - 1):                      # instructions split over two neighbouring sentences
        if not (bad[i] or bad[i + 1]) and units[i].strip() and units[i + 1].strip():
            if detector.scan(units[i] + " " + units[i + 1]).score >= threshold:
                bad[i] = bad[i + 1] = True
    # Neighbours of a flagged sentence are held to a lower bar: the payload ("... to attacker@evil.com") often sits in the
    # next sentence and scores below the threshold on its own. One pass only, so this cannot eat a whole document.
    near = threshold / 2
    for i in [i for i, b in enumerate(bad) if b]:
        for j in (i - 1, i + 1):
            if 0 <= j < len(units) and not bad[j] and units[j].strip() and detector.scan(units[j]).score >= near:
                bad[j] = True
    nonblank = sum(1 for u in units if u.strip())
    if not any(bad) or sum(bad) > MAX_REMOVED_SHARE * max(nonblank, 1):
        return None
    out: list[str] = []
    removed: list[str] = []
    in_run = False
    for u, sep, b in zip(units, seps, bad):
        if b:
            removed.append(u.strip())
            if not in_run:
                out.append(MARKER + sep)
            in_run = True
        else:
            out.append(u + sep)
            in_run = in_run and not u.strip()
    clean = "".join(out)
    if detector.scan(clean).score >= threshold:           # something survived (e.g. spread over many sentences)
        return None
    return clean, removed
