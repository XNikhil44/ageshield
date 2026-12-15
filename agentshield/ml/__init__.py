"""ML injection classifier: data tooling, baseline, loaders, evaluation.

Everything is imported lazily so `import agentshield.ml` stays cheap and the
heavy dependencies (scikit-learn, torch, transformers) are only needed when used.
"""

__all__ = ["Sample", "load_jsonl", "write_jsonl", "stats", "load_model", "load_detector"]


def __getattr__(name):
    if name in ("Sample", "load_jsonl", "write_jsonl", "stats"):
        from . import data
        return getattr(data, name)
    if name in ("load_model", "load_detector"):
        from . import models
        return getattr(models, name)
    raise AttributeError(name)
