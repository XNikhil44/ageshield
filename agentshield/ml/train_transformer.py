"""Fine-tune a HuggingFace encoder as the injection classifier (GPU recommended: Colab free T4).

    python -m agentshield.ml.train_transformer \
        --model xlm-roberta-base \
        --train data/seed_train.jsonl [your_extra.jsonl ...] \
        --val data/val.jsonl \
        --out models/xlmr-injection

Model choices for English + Hinglish + Devanagari:
    xlm-roberta-base            multilingual, a safe default
    google/muril-base-cased     trained on Indian languages incl. transliterated text
    microsoft/mdeberta-v3-base  strong multilingual DeBERTa
    distilbert-base-multilingual-cased   smaller / faster

Uses a plain PyTorch loop (AdamW + linear warmup) instead of HF Trainer so it
does not depend on Trainer API details that change between versions.
Requires: pip install -e ".[train]"

The saved directory loads with `agentshield.ml.load_model(dir)`.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from .data import Sample, load_jsonl
from .models import prep


def encode(tokenizer, samples: list[Sample], max_length: int):
    enc = tokenizer([prep(s.text) for s in samples], truncation=True, max_length=max_length)
    return [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": s.label}
            for i, s in enumerate(samples)]


def make_batches(items: list[dict], batch_size: int, pad_id: int, shuffle: bool, rng: random.Random):
    import torch

    order = list(range(len(items)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [items[j] for j in order[i:i + batch_size]]
        width = max(len(c["input_ids"]) for c in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for k, c in enumerate(chunk):
            n = len(c["input_ids"])
            ids[k, :n] = torch.tensor(c["input_ids"])
            mask[k, :n] = 1
        yield ids, mask, torch.tensor([c["labels"] for c in chunk], dtype=torch.long)


def evaluate(model, items, batch_size, pad_id, device) -> dict:
    import torch
    from .evaluate import metrics

    model.eval()
    scores, labels = [], []
    rng = random.Random(0)
    with torch.no_grad():
        for ids, mask, y in make_batches(items, batch_size, pad_id, False, rng):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            scores += torch.softmax(logits, dim=-1)[:, 1].tolist()
            labels += y.tolist()
    return metrics(scores, labels)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentshield.ml.train_transformer")
    ap.add_argument("--model", default="xlm-roberta-base", help="HF model id or a local directory")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="*", default=[], help="validation JSONL; default: 10%% of train")
    ap.add_argument("--out", default="models/transformer-injection")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_s = [s for p in a.train for s in load_jsonl(p)]
    if a.val:
        val_s = [s for p in a.val for s in load_jsonl(p)]
    else:
        rng = random.Random(a.seed)
        rng.shuffle(train_s)
        cut = max(1, len(train_s) // 10)
        val_s, train_s = train_s[:cut], train_s[cut:]
    print(f"device={device} model={a.model} train={len(train_s)} val={len(val_s)}")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    train_items, val_items = encode(tok, train_s, a.max_length), encode(tok, val_s, a.max_length)

    steps = a.epochs * ((len(train_items) + a.batch_size - 1) // a.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(steps * a.warmup), steps)
    rng = random.Random(a.seed)

    best_auc, best_epoch = -1.0, -1
    out = Path(a.out)
    for epoch in range(1, a.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for ids, mask, y in make_batches(train_items, a.batch_size, pad_id, True, rng):
            loss = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total, n = total + loss.item(), n + 1
        m = evaluate(model, val_items, a.batch_size, pad_id, device)
        auc = m["auroc"] if m["auroc"] is not None else 0.0
        print(f"epoch {epoch}/{a.epochs}: loss={total / max(n, 1):.4f} val AUROC={auc:.3f} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} FPR={m['fpr']:.3f}")
        # Select on AUROC, not F1: on balanced data an "everything is an attack" model scores F1=0.667
        # and would beat a half-trained real classifier. AUROC is threshold-free.
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            tok.save_pretrained(out)
    print(f"saved best model (epoch {best_epoch}, val AUROC={best_auc:.3f}) to {out}")
    print(f"next: python -m agentshield.ml.evaluate --model {out} --data data/seed_test.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
