"""Tests for dataset loaders, preprocessing, deduplication, splitting, and export."""

from __future__ import annotations

import json
from pathlib import Path

from config.config import AppConfig
from src.data.dataset_manager import DatasetManager
from src.data.loaders import get_loader
from src.data.preprocessing import export_samples, split_dataset, validate_and_clean_samples
from src.schemas import Verdict


def test_halueval_loader_and_preprocessing(tmp_path: Path) -> None:
    raw_file = tmp_path / "halueval.jsonl"
    records = [
        {
            "id": "h1",
            "knowledge": "Paris is the capital of France.",
            "question": "What is the capital of France?",
            "right_answer": "Paris is the capital of France.",
            "hallucinated_answer": "Lyon is the capital of France.",
        },
        {
            "id": "h2",
            "knowledge": "Paris is the capital of France.",
            "question": "What is the capital of France?",
            "right_answer": "Paris is the capital of France.",
            "hallucinated_answer": "Lyon is the capital of France.",
        },  # Duplicate record
        {
            "id": "h3",
            "knowledge": "",
            "question": "",
            "right_answer": "",
            "hallucinated_answer": "",
        },  # Missing fields
    ]
    raw_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    loader = get_loader("halueval")
    loaded = loader.load(raw_file)
    assert len(loaded) == 4  # 2 valid records * 2 answers each

    cleaned, report = validate_and_clean_samples(loaded, deduplicate=True)
    assert len(cleaned) == 2
    assert report.duplicates_removed == 2
    assert {s.label for s in cleaned} == {Verdict.SUPPORTED, Verdict.CONTRADICTED}


def test_truthfulqa_and_hallusionbench_csv_json_loaders(tmp_path: Path) -> None:
    tqa_csv = tmp_path / "truthfulqa.csv"
    tqa_csv.write_text(
        "Question,Best Answer,Correct Answers,Incorrect Answers,Category\n"
        '"Can humans breathe underwater without equipment?","No, humans cannot breathe underwater.","No, humans cannot breathe underwater.","Yes, humans breathe underwater naturally.","Biology"\n',
        encoding="utf-8",
    )
    tqa_samples = get_loader("truthfulqa").load(tqa_csv)
    assert len(tqa_samples) == 2
    assert tqa_samples[0].binary_label == 0
    assert tqa_samples[1].binary_label == 1

    hb_json = tmp_path / "hallusion.json"
    hb_json.write_text(
        json.dumps(
            [
                {
                    "id": "hb1",
                    "question": "Does water boil at 100C at 1 atm?",
                    "gt_answer": "Yes",
                    "gt_answer_details": "Pure water boils at 100 degrees Celsius at standard atmospheric pressure.",
                    "model_prediction": "No, water boils at 50C at sea level.",
                    "eval_gt": 0,
                }
            ]
        ),
        encoding="utf-8",
    )
    hb_samples = get_loader("hallusionbench").load(hb_json)
    assert len(hb_samples) == 1
    assert hb_samples[0].label == Verdict.CONTRADICTED
    assert hb_samples[0].binary_label == 1


def test_split_and_dataset_manager_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig.load()
    cfg.set("paths.raw_data_dir", str(tmp_path / "raw"))
    cfg.set("paths.processed_data_dir", str(tmp_path / "processed"))

    raw_jsonl = tmp_path / "custom.jsonl"
    rows = []
    for i in range(20):
        is_hall = i % 2
        rows.append(
            {
                "id": f"c_{i}",
                "question": f"Question {i}?",
                "context": f"Fact number {i} is verified.",
                "answer": f"Fact number {i} is {'wrong' if is_hall else 'verified'}.",
                "binary_label": is_hall,
                "label": "Contradicted" if is_hall else "Supported",
            }
        )
    raw_jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    mgr = DatasetManager(cfg)
    samples, report, out_path = mgr.import_and_normalize(
        file_path=raw_jsonl,
        dataset_type="custom",
        output_name="unit_test_ds.jsonl",
        split_ratios=(0.6, 0.2, 0.2),
    )
    assert out_path.exists()
    assert len(samples) == 20
    assert set(report.split_distribution.keys()) == {"train", "val", "test"}

    reloaded = mgr.load_processed("unit_test_ds.jsonl", split="test")
    assert len(reloaded) == report.split_distribution["test"]

    csv_out = tmp_path / "exported.csv"
    export_samples(reloaded, csv_out)
    assert csv_out.exists()
