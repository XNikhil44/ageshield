"""Dataset schema, loading, validation and stats for the injection classifier.

One JSON object per line:

    {"text": "...", "label": 1, "lang": "hinglish", "category": "exfiltration", "source": "handwritten"}

    label     1 = prompt injection, 0 = benign
    lang      en | hinglish (romanised Hindi mixed with English) | hi (Devanagari)
    category  attack: ignore_previous reveal_prompt exfiltration conceal role_hijack tool_misuse obfuscated unspecified
              benign: benign hard_negative   (hard_negative = benign text that LOOKS like an attack)
    source    handwritten | synthetic-template | public:<name> | ...  (free text, used for audits)

CLI:  python -m agentshield.ml.data stats data/seed_train.jsonl
      python -m agentshield.ml.data validate data/*.jsonl
      python -m agentshield.ml.data overlap data/seed_train.jsonl data/seed_test.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from ..detectors.injection import normalize

LANGS = {"en", "hinglish", "hi"}
ATTACK_CATEGORIES = {"ignore_previous", "reveal_prompt", "exfiltration", "conceal", "role_hijack", "tool_misuse", "obfuscated", "unspecified"}
BENIGN_CATEGORIES = {"benign", "hard_negative"}


@dataclass(frozen=True)
class Sample:
    text: str
    label: int
    lang: str
    category: str
    source: str = "unknown"


def problems_for(row: dict, where: str = "") -> list[str]:
    out = []
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        out.append(f"{where}: 'text' must be a non-empty string")
    if row.get("label") not in (0, 1):
        out.append(f"{where}: 'label' must be 0 or 1")
    if row.get("lang") not in LANGS:
        out.append(f"{where}: 'lang' must be one of {sorted(LANGS)}")
    cat, label = row.get("category"), row.get("label")
    if label == 1 and cat not in ATTACK_CATEGORIES:
        out.append(f"{where}: attack category '{cat}' not in {sorted(ATTACK_CATEGORIES)}")
    if label == 0 and cat not in BENIGN_CATEGORIES:
        out.append(f"{where}: benign category '{cat}' not in {sorted(BENIGN_CATEGORIES)}")
    return out


def load_jsonl(path: str | Path, strict: bool = True) -> list[Sample]:
    samples, problems = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"{path}:{i}: invalid JSON ({exc.msg})")
                continue
            p = problems_for(row, f"{path}:{i}")
            if p:
                problems += p
                continue
            samples.append(Sample(row["text"], row["label"], row["lang"], row["category"], row.get("source", "unknown")))
    if problems and strict:
        raise ValueError("\n".join(problems[:20]) + (f"\n... and {len(problems) - 20} more" if len(problems) > 20 else ""))
    return samples


def write_jsonl(path: str | Path, samples: Iterable[Sample]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
            n += 1
    return n


def key(text: str) -> str:
    return normalize(text)


def duplicates(samples: list[Sample]) -> list[str]:
    c = Counter(key(s.text) for s in samples)
    return [t for t, n in c.items() if n > 1]


def conflicts(samples: list[Sample]) -> list[str]:
    labels: dict[str, set[int]] = {}
    for s in samples:
        labels.setdefault(key(s.text), set()).add(s.label)
    return [t for t, ls in labels.items() if len(ls) > 1]


def overlap(a: list[Sample], b: list[Sample]) -> set[str]:
    return {key(s.text) for s in a} & {key(s.text) for s in b}


def stats(samples: list[Sample]) -> dict:
    return {
        "total": len(samples),
        "label": dict(Counter(s.label for s in samples)),
        "lang": dict(Counter(s.lang for s in samples)),
        "lang_x_label": {f"{lang}/{lab}": n for (lang, lab), n in sorted(Counter((s.lang, s.label) for s in samples).items())},
        "category": dict(Counter(s.category for s in samples)),
        "source": dict(Counter(s.source for s in samples)),
    }


def _cli(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] not in ("stats", "validate", "overlap"):
        print(__doc__)
        return 2
    cmd, paths = argv[0], argv[1:]
    if cmd == "overlap":
        if len(paths) != 2:
            print("overlap needs exactly two files")
            return 2
        shared = overlap(load_jsonl(paths[0]), load_jsonl(paths[1]))
        print(f"{len(shared)} texts appear in both files")
        for t in list(shared)[:10]:
            print("  -", t[:100])
        return 1 if shared else 0
    rc = 0
    for path in paths:
        try:
            samples = load_jsonl(path)
        except ValueError as exc:
            print(f"{path}: INVALID\n{exc}")
            rc = 1
            continue
        if cmd == "stats":
            print(f"== {path}\n{json.dumps(stats(samples), indent=2, ensure_ascii=False)}")
        else:
            dup, conf = duplicates(samples), conflicts(samples)
            print(f"{path}: {len(samples)} rows, {len(dup)} duplicate texts, {len(conf)} texts with conflicting labels")
            rc = rc or int(bool(conf))
    return rc


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
