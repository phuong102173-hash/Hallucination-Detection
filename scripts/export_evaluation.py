"""CLI script to compute Precision, Recall, F1, Accuracy, ROC-AUC from batch predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import EvaluationEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Tính chỉ số đánh giá từ tệp dự đoán JSONL.")
    parser.add_argument("--input", required=True, help="Đường dẫn tệp batch_predictions.jsonl")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out-csv", default="results/evaluation_summary.csv")
    parser.add_argument("--out-json", default="results/evaluation_summary.json")
    args = parser.parse_args()

    in_path = Path(args.input)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            grouped.setdefault(str(row.get("method_name", "unknown")), []).append(row)

    engine = EvaluationEngine(threshold=args.threshold)
    metrics_list = []
    for method_name, items in grouped.items():
        y_true = [int(x["y_true"]) for x in items if x.get("y_true") in (0, 1)]
        y_scores = [
            float(x["hallucination_score"])
            for x in items
            if x.get("y_true") in (0, 1) and x.get("hallucination_score") is not None
        ]
        y_pred = [
            1 if float(x["hallucination_score"]) >= args.threshold else 0
            for x in items
            if x.get("y_true") in (0, 1) and x.get("hallucination_score") is not None
        ]
        met = engine.compute_binary_metrics(
            method_name=method_name,
            level="answer_level",
            y_true=y_true[: len(y_pred)],
            y_pred=y_pred,
            y_scores=y_scores if len(y_scores) == len(y_pred) else None,
            total_samples=len(items),
        )
        metrics_list.append(met)
        print(
            f"{method_name}: P={met.precision}, R={met.recall}, F1={met.f1_score}, "
            f"Acc={met.accuracy}, AUC={met.roc_auc}"
        )

    engine.export_metrics_csv(metrics_list, args.out_csv)
    engine.export_metrics_json(metrics_list, args.out_json)
    print(f"Đã xuất báo cáo tại {args.out_csv} và {args.out_json}")


if __name__ == "__main__":
    main()
