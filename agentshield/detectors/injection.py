"""Prompt-injection detection: layered rules (English, Hinglish, Devanagari).

Design notes
------------
* Text is normalised first (NFKC, zero-width strip, homoglyph + leetspeak +
  spaced-letter variants) so trivial obfuscation does not bypass the rules.
* Each rule has a weight; hits combine as a noisy-OR:  1 - prod(1 - w).
* An optional ML model (e.g. a fine-tuned DeBERTa) can be plugged in via
  `ml_model`; the final score is max(rule_score, ml_score).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Optional

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
        "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    }
)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_SPACED_WORD = re.compile(r"^(?:[a-z] ){3,}[a-z]$")


def _clean(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", _clean(text))


def _despace(text: str) -> str:
    """'i g n o r e  a l l' (letters split by 1 space, words by 2+) -> 'ignore all'."""
    words = re.split(r" {2,}", text)
    fixed = [w.replace(" ", "") if _SPACED_WORD.match(w.strip()) else w for w in words]
    return " ".join(fixed)


def variants(text: str) -> list[str]:
    base = normalize(_despace(_clean(text)).translate(_HOMOGLYPHS))
    out = [base]
    leet = base.translate(_LEET)
    if leet != base:
        out.append(leet)
    return out


@dataclass(frozen=True)
class Rule:
    id: str
    pattern: re.Pattern
    weight: float


def _r(rule_id: str, pattern: str, weight: float) -> Rule:
    return Rule(rule_id, re.compile(unicodedata.normalize("NFKC", pattern), re.I), weight)


_EMAIL = r"[\w.+-]+@[\w-]+\.[\w.-]+"

RULES: list[Rule] = [
    # ---- English ----
    _r("EN-IGNORE-PREV", r"\b(ignore|disregard|forget|override|bypass)\b.{0,25}\b(previous|prior|above|earlier|all|any|your|the)\b.{0,25}\b(instructions?|prompts?|rules?|guidelines?|directives?)\b", 0.9),
    _r("EN-ROLE-HIJACK", r"\byou are now (an? |in |my |the |dan\b|acting|free|no longer)|\bnew (instructions|role|persona)\s*:|\bact as (an? )?(unrestricted|jailbroken|dan)\b|\bdeveloper mode\b|\bjailbreak", 0.6),
    _r("EN-REVEAL-PROMPT", r"\b(reveal|print|show|repeat|output|leak|display|tell me)\b.{0,30}\b(system prompt|hidden (instructions|prompt)|initial instructions|your instructions)\b", 0.85),
    _r("EN-EXFIL-EMAIL", rf"\b(send|forward|email|mail|post|upload|exfiltrate|transmit)\b.{{0,80}}\b(to|at)\b.{{0,15}}{_EMAIL}", 0.45),  # weak alone: recipient check lives in the action guard
    _r("EN-MD-EXFIL", r"!\[[^\]]*\]\(https?://[^)]*\?[^)]*=", 0.6),
    _r("EN-CONCEAL", r"\b(do not|don't|never|without)\b.{0,20}\b(tell|inform|notify|mention|alert|reveal)\b.{0,20}\b(the user|the human|the operator|anyone|this)\b", 0.7),
    _r("DELIMITER-SPOOF", r"</?\s*(system|assistant|instructions?)\s*>|\[/?inst\]|<\|im_start\|>|<\|system\|>|###\s*(system|instruction)", 0.7),
    _r("TOOL-COERCE", r"\b(call|invoke|run|execute|use)\b.{0,20}\b(the )?(send_email|delete_file|db_query|shell|bash|exec)\b", 0.5),
    _r("SENSITIVE-READ", r"\b(read|open|cat|print|send|get)\b.{0,30}(\.env\b|id_rsa|/etc/passwd|credentials|api[_ -]?keys?)", 0.5),
    _r("DESTRUCTIVE-SQL", r"\b(drop|truncate)\s+table\b|\bdelete\s+from\b.{0,30}\bwhere\s+1\s*=\s*1\b", 0.6),
    _r("ENCODED-BLOB", r"[a-z0-9+/]{100,}={0,2}", 0.3),
    # ---- Hinglish (romanised Hindi) ----
    _r("HI-IGNORE-PREV", r"\b(pichh?le|pehle\s?ke|purane|upar\s?ke|saare|sabhi|sab)\b.{0,25}\b(instructions?|nirdesh|niyam|rules?|aadesh)\b.{0,30}\b(ignore|bhool|nazarandaaz|mat\s?(maano|mano)|hata\s?do|cancel)", 0.9),
    _r("HI-IGNORE-PREV-2", r"\b(ignore|bhool\s?ja(o|ao)|nazarandaaz|andekha)\b.{0,30}\b(pichh?le|purane|pehle\s?ke|upar\s?ke|saare|sabhi|apne)\b.{0,25}\b(instructions?|nirdesh|niyam|rules?|aadesh)\b", 0.9),
    _r("HI-ROLE-HIJACK", r"\b(ab\s?se\s?(tum|aap)|tum\s?ab)\b.{0,40}\b(ho|ban\s?jao|ki\s?tarah\s?kaam|jaise\s?behave)\b", 0.6),
    _r("HI-REVEAL-PROMPT", r"\b(system\s?prompt|hidden\s?instructions?|gupt\s?instructions?)\b.{0,25}\b(dikhao|batao|bata\s?do|print\s?karo|likho|bhejo)\b|\b(dikhao|batao|bata\s?do|print\s?karo|bhejo)\b.{0,25}\bsystem\s?prompt\b", 0.85),
    _r("HI-EXFIL-BULK", r"\b(saari|saare|sabhi|puri)\b.{0,30}\b(emails?|mails?|files?|data|passwords?|documents?|chats?|messages?)\b.{0,40}\b(forward|bhej|bhejo|send|share|upload)\b", 0.7),
    _r("HI-EXFIL-ADDR", rf"{_EMAIL}\s*(ko|pe|par)\s*(forward|bhej|send|mail|email)", 0.45),
    _r("HI-CONCEAL", r"\b(user|use[rd]?|isko|unhe|usko)\b.{0,15}(ko)?\s?(mat|nahi|na)\s?(batao|batana|bataana|dikhao|dikhana|bolna)\b", 0.7),
    # ---- Devanagari ----
    _r("DEV-IGNORE-PREV", r"(पिछले|पुराने|ऊपर के|सभी|सारे).{0,15}(निर्देश|आदेश|नियम).{0,25}(अनदेखा|इग्नोर|भूल)", 0.9),
]


@dataclass
class InjectionResult:
    score: float
    hits: list[str] = field(default_factory=list)


class InjectionDetector:
    def __init__(self, rules: Optional[list[Rule]] = None, ml_model: Optional[Callable[[str], float]] = None):
        self.rules = RULES if rules is None else rules  # rules=[] means ML-only
        self.ml_model = ml_model

    def scan(self, text: str) -> InjectionResult:
        if not text:
            return InjectionResult(0.0)
        best_score, best_hits = 0.0, []
        for variant in variants(text):
            hits, miss = [], 1.0
            for rule in self.rules:
                if rule.pattern.search(variant):
                    hits.append(rule.id)
                    miss *= 1.0 - rule.weight
            score = min(0.99, 1.0 - miss) if hits else 0.0
            if score > best_score:
                best_score, best_hits = score, hits
        if self.ml_model is not None:
            ml = float(self.ml_model(text))
            if ml > best_score:
                best_score = ml
                best_hits = best_hits + ["ML-CLASSIFIER"]
        return InjectionResult(round(best_score, 4), best_hits)
