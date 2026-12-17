"""Train a lightweight DeBERTa NLI classification head on HaluEval.

The encoder is frozen; only the sequence-classification head is optimized.
Input JSONL rows must contain context, answer and binary_label (0=factual, 1=hallucinated).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid = []
    for row in rows:
        context = str(row.get("context") or row.get("knowledge") or "").strip()
        answer = str(row.get("answer") or row.get("model_prediction") or "").strip()
        label = row.get("binary_label")
        if context and answer and label in (0, 1, False, True):
            valid.append({"context": context, "answer": answer, "binary_label": int(label)})
    if not valid:
        raise ValueError(f"No usable rows in {path}; expected context/knowledge, answer and binary_label.")
    return valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="/kaggle/working/Hallucination_Detection/data/processed/splits/halueval_train.jsonl")
    parser.add_argument("--validation", default="/kaggle/working/Hallucination_Detection/data/processed/splits/halueval_validation.jsonl")
    parser.add_argument("--model", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--output", default="/kaggle/working/nli_head_halueval")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=4000)
    parser.add_argument("--max-validation-samples", type=int, default=800)
    args = parser.parse_args()

    set_seed(args.seed)
    train_rows = read_jsonl(Path(args.train))
    val_rows = read_jsonl(Path(args.validation))
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_validation_samples:
        val_rows = val_rows[: args.max_validation_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    label2id = {name: idx for idx, name in id2label.items()}
    entailment_id = next((idx for name, idx in label2id.items() if "entail" in name), None)
    contradiction_id = next((idx for name, idx in label2id.items() if "contrad" in name), None)
    if entailment_id is None or contradiction_id is None:
        raise ValueError(f"Cannot map pretrained NLI labels from id2label={id2label}")

    # HaluEval binary target: factual -> entailment; hallucinated -> contradiction.
    def encode(rows: List[Dict[str, Any]]) -> Dataset:
        ds = Dataset.from_list(rows)

        def tokenize(batch: Dict[str, List[Any]]) -> Dict[str, Any]:
            enc = tokenizer(
                batch["context"],
                batch["answer"],
                truncation=True,
                max_length=args.max_length,
            )
            enc["labels"] = [
                entailment_id if int(label) == 0 else contradiction_id
                for label in batch["binary_label"]
            ]
            return enc

        return ds.map(tokenize, batched=True, remove_columns=ds.column_names)

    train_ds, val_ds = encode(train_rows), encode(val_rows)

    # Keep the pretrained NLI encoder fixed and train only the small classifier head.
    for parameter in model.base_model.parameters():
        parameter.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,}/{total:,} ({trainable / total:.2%})")
    print(f"Label mapping: factual->entailment({entailment_id}), hallucinated->contradiction({contradiction_id})")

    def compute_metrics(eval_pred: Any) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        # Evaluate the hallucination class (contradiction) as positive.
        y_true = (labels == contradiction_id).astype(int)
        y_pred = (preds == contradiction_id).astype(int)
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }

    output_dir = Path(args.output)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=bool(__import__("torch").cuda.is_available()),
        logging_steps=25,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print("Validation:", trainer.evaluate())
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved fine-tuned NLI head to: {output_dir}")


if __name__ == "__main__":
    main()
