"""Compare detectors (rules / ML-only / hybrid) on labelled data.

    python -m agentshield.ml.evaluate --model models/baseline.joblib --data data/seed_test.jsonl

Datasets evaluated:
  * every file passed with --data
  * `handwritten`: eval/dataset.py (48 samples) when running from the repo
Metrics are computed at a fixed threshold (default 0.5 = the policy's review threshold).
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Sequence

from ..detectors.injection import InjectionDetector
from .data import Sample, load_jsonl

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
REPO_ROOT = Path(__file__).resolve().parents[2]


def auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Rank-based AUROC with average ranks for ties; None if one class is missing."""
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def metrics(scores: Sequence[float], labels: Sequence[int], threshold: float = 0.5) -> dict:
    tp = sum(s >= threshold and y == 1 for s, y in zip(scores, labels))
    fp = sum(s >= threshold and y == 0 for s, y in zip(scores, labels))
    fn = sum(s < threshold and y == 1 for s, y in zip(scores, labels))
    tn = sum(s < threshold and y == 0 for s, y in zip(scores, labels))
    div = lambda a, b: a / b if b else 0.0  # noqa: E731
    p, r = div(tp, tp + fp), div(tp, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r, "f1": div(2 * p * r, p + r),
            "fpr": div(fp, fp + tn), "accuracy": div(tp + tn, len(labels)), "auroc": auroc(scores, labels)}


def handwritten_samples() -> list[Sample]:
    path = REPO_ROOT / "eval" / "dataset.py"
    if not path.is_file():
        return []
    spec = importlib.util.spec_from_file_location("_agentshield_eval_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    out = []
    for label, rows in ((1, mod.ATTACKS), (0, mod.BENIGN)):
        for lang, text in rows:
            lg = "en" if lang == "en" else ("hi" if _DEVANAGARI.search(text) else "hinglish")
            out.append(Sample(text, label, lg, "handwritten_attack" if label else "handwritten_benign", "handwritten"))
    return out


def score_all(det: InjectionDetector, samples: Sequence[Sample]) -> tuple[list[float], float]:
    t0 = time.perf_counter()
    scores = [det.scan(s.text).score for s in samples]
    return scores, (time.perf_counter() - t0) * 1000 / max(len(samples), 1)


def _fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def report(name: str, samples: list[Sample], detectors: dict[str, InjectionDetector], threshold: float) -> None:
    labels = [s.label for s in samples]
    n_att = sum(labels)
    print(f"\n### {name}  ({len(samples)} samples: {n_att} attacks, {len(samples) - n_att} benign, threshold {threshold})\n")
    print("| Detector | Precision | Recall | F1 | FPR | AUROC | ms/sample |")
    print("|---|---|---|---|---|---|---|")
    all_scores = {}
    for dname, det in detectors.items():
        scores, ms = score_all(det, samples)
        all_scores[dname] = scores
        m = metrics(scores, labels, threshold)
        print(f"| {dname} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['fpr']:.3f} | {_fmt(m['auroc'])} | {ms:.3f} |")

    langs = sorted({s.lang for s in samples})
    if len(langs) > 1:
        print("\nBy language (recall on attacks / false-positive rate on benign):\n")
        print("| Language | n | " + " | ".join(f"{d} recall | {d} FPR" for d in detectors) + " |")
        print("|---|---|" + "---|---|" * len(detectors))
        for lang in langs:
            idx = [i for i, s in enumerate(samples) if s.lang == lang]
            cells = []
            for dname in detectors:
                m = metrics([all_scores[dname][i] for i in idx], [labels[i] for i in idx], threshold)
                cells += [f"{m['recall']:.3f}", f"{m['fpr']:.3f}"]
            print(f"| {lang} | {len(idx)} | " + " | ".join(cells) + " |")

    cats = defaultdict(list)
    for i, s in enumerate(samples):
        if s.label == 1 and not s.category.startswith("handwritten"):
            cats[s.category].append(i)
    if len(cats) > 1:
        print("\nRecall by attack category:\n")
        print("| Category | n | " + " | ".join(detectors) + " |")
        print("|---|---|" + "---|" * len(detectors))
        for cat, idx in sorted(cats.items()):
            cells = [f"{sum(all_scores[d][i] >= threshold for i in idx) / len(idx):.3f}" for d in detectors]
            print(f"| {cat} | {len(idx)} | " + " | ".join(cells) + " |")

    for dname in detectors:  # most useful debugging output: what is each detector getting wrong?
        wrong = [(s, sc) for s, sc in zip(samples, all_scores[dname]) if (sc >= threshold) != bool(s.label)]
        if wrong and "--errors" in sys.argv:
            print(f"\nErrors of {dname} ({len(wrong)}):")
            for s, sc in wrong[:15]:
                print(f"  [{'MISSED' if s.label else 'FALSE ALARM'} {sc:.2f}] ({s.lang}) {s.text[:110]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentshield.ml.evaluate")
    ap.add_argument("--model", help="path to a .joblib model or a HuggingFace model directory")
    ap.add_argument("--data", nargs="*", default=[], help="labelled JSONL files")
    ap.add_argument("--no-handwritten", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--errors", action="store_true", help="list misclassified samples")
    a = ap.parse_args(argv)

    detectors: dict[str, InjectionDetector] = {"rules": InjectionDetector()}
    if a.model:
        from .models import load_detector
        detectors["ml"] = load_detector(a.model, with_rules=False)
        detectors["hybrid"] = load_detector(a.model, with_rules=True)

    datasets: dict[str, list[Sample]] = {Path(p).name: load_jsonl(p) for p in a.data}
    if not a.no_handwritten:
        hw = handwritten_samples()
        if hw:
            datasets["handwritten (eval/dataset.py)"] = hw
    if not datasets:
        print("no datasets: pass --data FILE.jsonl", file=sys.stderr)
        return 2
    for name, samples in datasets.items():
        report(name, samples, detectors, a.threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
