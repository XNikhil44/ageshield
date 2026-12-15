"""Train the CPU baseline: char n-gram TF-IDF + logistic regression.

    python -m agentshield.ml.train_baseline --train data/seed_train.jsonl --out models/baseline.joblib

Why a baseline: it trains in seconds without a GPU, so you can test the whole
pipeline (data -> model -> firewall -> benchmark) before the transformer, and it
is the number the transformer has to beat.
Requires: pip install -e ".[ml]"
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from .data import Sample, load_jsonl
from .models import SklearnModel, prep


def build_pipeline(C: float = 4.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000)),
        ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced")),
    ])


def fit(samples: list[Sample], C: float = 4.0) -> SklearnModel:
    pipe = build_pipeline(C)
    pipe.fit([prep(s.text) for s in samples], [s.label for s in samples])
    return SklearnModel(pipe)


def split(samples: list[Sample], val_share: float, seed: int) -> tuple[list[Sample], list[Sample]]:
    rng = random.Random(seed)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    n_val = int(len(idx) * val_share)
    val = [samples[i] for i in idx[:n_val]]
    train = [samples[i] for i in idx[n_val:]]
    return train, val


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentshield.ml.train_baseline")
    ap.add_argument("--train", nargs="+", required=True, help="one or more JSONL files")
    ap.add_argument("--out", default="models/baseline.joblib")
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    samples = [s for path in a.train for s in load_jsonl(path)]
    print(f"loaded {len(samples)} samples from {len(a.train)} file(s)")

    if a.val_share > 0:
        tr, va = split(samples, a.val_share, a.seed)
        m = fit(tr, a.C)
        scores = m.predict_batch([prep(s.text) for s in va])
        from .evaluate import metrics
        r = metrics(scores, [s.label for s in va])
        print(f"random validation split ({len(va)} rows): P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FPR={r['fpr']:.3f}")
        print("  note: a random split of template data is optimistic; use eval/ and data/seed_test.jsonl for the real number")

    model = fit(samples, a.C)  # final model sees all data
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out)
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
