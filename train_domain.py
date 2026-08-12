"""Fine-tune the domain-relevance classifier used by the compressor.

Each line of the data files is JSON::

    {"text": "mark the (function) is called twice", "label": 1}

The target noun is wrapped in parentheses in the ``text``.  ``label`` is
1 for domain-relevant (must be preserved) and 0 otherwise.

Usage::

    uv run --extra domain python train_domain.py \
        --train train.jsonl --valid valid.jsonl \
        --model distilbert-base-uncased --output models/domain
"""

from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


class RelevanceDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int) -> None:
        self.items: list[tuple[dict, int]] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                enc = tokenizer(row["text"], truncation=True, max_length=max_len)
                self.items.append((enc, int(row["label"])))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        enc, label = self.items[i]
        return {k: torch.tensor(v) for k, v in enc.items()} | {
            "labels": torch.tensor(label)
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="train-domain", description=__doc__,
    )
    parser.add_argument("--train", required=True, help="JSONL training data")
    parser.add_argument("--valid", default=None, help="optional JSONL validation data")
    parser.add_argument(
        "--model",
        default="distilbert-base-uncased",
        help="base model name or local path (bert-tiny: prajjwal1/bert-tiny)",
    )
    parser.add_argument("--output", default="models/domain", help="output directory")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=96)
    args = parser.parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)

    train = RelevanceDataset(args.train, tokenizer, args.max_len)
    valid = RelevanceDataset(args.valid, tokenizer, args.max_len) if args.valid else None

    training = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr,
        eval_strategy="epoch" if valid else "no",
        save_strategy="epoch",
        load_best_model_at_end=bool(valid),
        report_to=[],
        push_to_hub=False,
        save_total_limit=1,
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=train,
        eval_dataset=valid,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=(
            lambda p: _accuracy(p) if valid else None
        ),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved fine-tuned model + tokenizer to: {args.output}")
    return 0


def _accuracy(pred):
    import numpy as np

    preds = np.argmax(pred.predictions, axis=1)
    return {"accuracy": float((preds == pred.label_ids).mean())}


if __name__ == "__main__":
    raise SystemExit(main())
