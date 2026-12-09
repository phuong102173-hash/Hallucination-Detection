"""Batch detection CLI script for running selected methods on normalized JSONL datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import AppConfig
from src.data.dataset_manager import DatasetManager
from src.detection.engine import METHOD_ORDER, DetectionEngine
from src.models.model_manager import ModelManager
from src.schemas import DetectionRequest, MethodStatus


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy batch hallucination detection trên dataset chuẩn hóa.")
    parser.add_argument("--dataset", required=True, help="Tên tệp JSONL trong data/processed/")
    parser.add_argument("--split", default="test", help="Split cần chạy (train/val/test/all)")
    parser.add_argument("--methods", nargs="+", default=["factscore"], choices=METHOD_ORDER)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--load-models", action="store_true", help="Tự động tải model cần thiết cho các phương pháp chọn.")
    parser.add_argument("--output", default="results/batch_predictions.jsonl")
    args = parser.parse_args()

    cfg = AppConfig.load()
    ds_mgr = DatasetManager(cfg)
    model_mgr = ModelManager(cfg)

    if args.load_models:
        if "hhem" in args.methods:
            model_mgr.load_model("hhem")
        if "nli" in args.methods:
            model_mgr.load_model("nli")
        if "llm_judge" in args.methods:
            model_mgr.load_model("qwen_judge")

    engine = DetectionEngine(config=cfg, model_manager=model_mgr)
    samples = ds_mgr.load_processed(args.dataset, split=args.split, limit=args.limit)

    out_path = cfg.resolve_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    skipped_pending = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            if sample.prediction_status == "pending" or not sample.answer.strip():
                skipped_pending += 1
                continue
            req = DetectionRequest(question=sample.question, context=sample.context, answer=sample.answer)
            report = engine.run(req, methods=args.methods)
            for method_name, res in report.method_results.items():
                if res.status != MethodStatus.COMPLETED:
                    continue
                record = {
                    "sample_id": sample.sample_id,
                    "source_dataset": sample.source_dataset,
                    "method_name": method_name,
                    "y_true": sample.binary_label,
                    "verdict": res.verdict.value,
                    "hallucination_score": res.hallucination_score,
                    "support_score": res.support_score,
                    "latency_ms": res.latency_ms,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Đã ghi kết quả batch vào {out_path} (bỏ qua {skipped_pending} mẫu pending chưa có prediction).")


if __name__ == "__main__":
    main()
