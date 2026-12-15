"""Model wrappers that plug into `InjectionDetector(ml_model=...)`.

A model is any callable `text -> probability that the text is an injection`.
Both wrappers score every normalised variant of the input (zero-width stripped,
homoglyphs mapped, leetspeak undone) and return the maximum, so obfuscation
does not bypass the classifier the same way it does not bypass the rules.

SECURITY: `.joblib` files are pickles. Only load files you trained yourself or
got from a source you trust; loading an untrusted pickle can run arbitrary code.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from ..detectors.injection import InjectionDetector, variants


def prep(text: str) -> str:
    """The exact preprocessing used for training and inference (base variant)."""
    return variants(text)[0]


class _Scorer:
    # Long documents are scored in overlapping windows and the maximum is taken.
    # Without this an injection at the end of a long page is diluted (TF-IDF) or
    # truncated away (transformers' max_length) and the score drops.
    chunk_chars = 400
    chunk_overlap = 100

    def predict_batch(self, texts: Sequence[str]) -> list[float]:  # pragma: no cover - interface
        raise NotImplementedError

    def chunks(self, text: str) -> list[str]:
        if len(text) <= self.chunk_chars:
            return [text]
        step = self.chunk_chars - self.chunk_overlap
        return [text[i:i + self.chunk_chars] for i in range(0, max(len(text) - self.chunk_overlap, 1), step)]

    def __call__(self, text: str) -> float:
        return float(max(self.predict_batch([v for c in self.chunks(text) for v in variants(c)])))


class SklearnModel(_Scorer):
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict_batch(self, texts: Sequence[str]) -> list[float]:
        return [float(p) for p in self.pipeline.predict_proba(list(texts))[:, 1]]

    def save(self, path: str | Path) -> None:
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": "sklearn-injection", "version": 1, "pipeline": self.pipeline}, path)

    @classmethod
    def load(cls, path: str | Path) -> "SklearnModel":
        import joblib
        blob = joblib.load(path)
        if not isinstance(blob, dict) or blob.get("kind") != "sklearn-injection":
            raise ValueError(f"{path} is not an AgentShield sklearn model")
        return cls(blob["pipeline"])


class TransformerModel(_Scorer):
    """A fine-tuned HuggingFace sequence classifier (label 1 = injection)."""

    def __init__(self, path: str | Path, max_length: int = 256, batch_size: int = 16, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.max_length, self.batch_size = max_length, batch_size

    def predict_batch(self, texts: Sequence[str]) -> list[float]:
        torch, out = self._torch, []
        texts = list(texts)
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(texts[i:i + self.batch_size], truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1)[:, 1]
            out += probs.tolist()
        return out


def load_model(path: str | Path) -> _Scorer:
    p = Path(path)
    if p.is_dir():
        return TransformerModel(p)
    if not p.is_file():
        raise FileNotFoundError(f"model not found: {p}")
    return SklearnModel.load(p)


def load_detector(path: str | Path, with_rules: bool = True) -> InjectionDetector:
    """Detector = rules + ML (max of both). `with_rules=False` gives ML-only."""
    return InjectionDetector(rules=None if with_rules else [], ml_model=load_model(path))
