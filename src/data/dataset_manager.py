"""Dataset manager for importing, inspecting, grouped splitting, and exporting datasets."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.config import AppConfig
from src.data.loaders import get_loader
from src.data.preprocessing import (
    SplitReport,
    ValidationReport,
    check_group_leakage,
    export_samples,
    grouped_split_dataset,
    validate_and_clean_samples,
)
from src.schemas import DatasetSample
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DatasetManager:
    """Manages normalized datasets stored under data/processed/."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig.load()
        self.raw_dir = self.config.raw_data_dir
        self.processed_dir = self.config.processed_data_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def import_and_normalize(
        self,
        file_path: str | Path,
        dataset_type: str,
        output_name: str,
        split_ratios: Optional[Tuple[float, float, float]] = (0.7, 0.15, 0.15),
        drop_missing_context: bool = False,
        deduplicate: bool = True,
        random_seed: int = 42,
        preserve_official_splits: bool = True,
    ) -> Tuple[List[DatasetSample], ValidationReport, Path]:
        """Load a raw CSV/JSON/JSONL file, validate, grouped-split, and save as normalized JSONL."""
        loader = get_loader(dataset_type)
        raw_samples = loader.load(file_path)
        cleaned, report = validate_and_clean_samples(
            raw_samples,
            drop_missing_context=drop_missing_context,
            deduplicate=deduplicate,
        )

        split_report: Optional[SplitReport] = None
        if split_ratios is not None and cleaned:
            cleaned, split_report = grouped_split_dataset(
                cleaned,
                train_ratio=split_ratios[0],
                val_ratio=split_ratios[1],
                test_ratio=split_ratios[2],
                random_seed=random_seed,
                preserve_official_splits=preserve_official_splits,
            )
            report.split_distribution = split_report.split_distribution
            report.issues.extend(split_report.notes)

        safe_name = output_name if output_name.endswith(".jsonl") else f"{output_name}.jsonl"
        dest_path = self.processed_dir / safe_name
        export_samples(cleaned, dest_path)

        overlap_count, _ = check_group_leakage(cleaned)
        meta_path = dest_path.with_suffix(".meta.json")
        meta_payload = {
            "dataset_name": safe_name,
            "source_type": dataset_type,
            "total_samples": len(cleaned),
            "total_groups": report.group_count,
            "pending_count": report.pending_count,
            "image_count": report.image_count,
            "group_overlap_count": overlap_count,
            "preserved_official_splits": split_report.preserved_official_splits if split_report else False,
            "label_distribution": report.label_distribution,
            "split_distribution": report.split_distribution,
            "split_ratios_actual": split_report.split_ratios_actual if split_report else {},
            "issues": report.issues,
        }
        meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return cleaned, report, dest_path

    
    def list_processed_datasets(self) -> List[Dict[str, Any]]:
        """List approved normalized datasets and unlocked HaluEval splits."""

        entries: List[Dict[str, Any]] = []

        # Root-level independent benchmarks.
        root_datasets = [
            "truthfulqa_normalized.jsonl",
            "hallusionbench_normalized.jsonl",
        ]

        # Approved HaluEval splits. Test features contain no labels.
        split_datasets = [
            "halueval_train.jsonl",
            "halueval_validation.jsonl",
            "halueval_prompt_development.jsonl",
            "halueval_calibration.jsonl",
            "halueval_test_features.jsonl",
        ]

        approved_files = [
            (self.processed_dir / name, name)
            for name in root_datasets
        ] + [
            (self.processed_dir / "splits" / name, f"splits/{name}")
            for name in split_datasets
        ]

        for file_path, display_name in approved_files:
            if not file_path.is_file():
                continue

            entries.append(
                {
                    "name": display_name,
                    "path": str(file_path),
                    "size_kb": round(file_path.stat().st_size / 1024, 2),
                    "source_type": (
                        "HaluEval split"
                        if display_name.startswith("splits/")
                        else "independent benchmark"
                    ),
                    "total_samples": None,
                    "total_groups": None,
                    "pending_count": None,
                    "image_count": None,
                    "group_overlap_count": None,
                    "label_distribution": {},
                    "split_distribution": {},
                }
            )

        return entries


    
    
    def load_processed(
        self,
        dataset_name: str,
        split: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[DatasetSample]:
        """Load a normalized dataset, excluding locked test labels."""

        relative_path = Path(dataset_name)

        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("Invalid dataset path.")

        path = (self.processed_dir / relative_path).resolve()

        if not path.is_relative_to(self.processed_dir.resolve()):
            raise ValueError("Dataset path is outside processed directory.")

        if path.name == "halueval_test_labels_locked.jsonl":
            raise PermissionError("Test labels are locked.")

        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")

        loader = get_loader("custom")
        samples = loader.load(path)

        if split and split != "all":
            samples = [s for s in samples if s.split == split]

        if limit is not None:
            samples = samples[:limit]

        return samples


    
    def load_test_labels_for_final_evaluation(
        self,
        confirm_final_evaluation: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Load locked HaluEval test labels only after explicit confirmation.
        Verifies SHA-256 and sample count before returning labels.
        """

        if confirm_final_evaluation is not True:
            raise PermissionError(
                "Explicit confirmation is required for final evaluation."
            )

        splits_dir = self.processed_dir / "splits"
        manifest_path = splits_dir / "halueval_test_lock_manifest.json"
        labels_path = splits_dir / "halueval_test_labels_locked.jsonl"

        if not manifest_path.is_file() or not labels_path.is_file():
            raise FileNotFoundError(
                "Test label file or lock manifest is missing."
            )

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if manifest.get("status") != "locked":
            raise PermissionError("Test label manifest is not locked.")

        if manifest.get("label_access_policy") != "Final evaluation only":
            raise PermissionError("Invalid test label access policy.")

        actual_hash = hashlib.sha256(
            labels_path.read_bytes()
        ).hexdigest()

        expected_hash = manifest.get("labels_sha256", "").lower()

        if actual_hash.lower() != expected_hash:
            raise ValueError(
                "Test labels SHA-256 mismatch. Access denied."
            )

        records: List[Dict[str, Any]] = []

        with labels_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Invalid test label at line {line_number}."
                    )

                if not record.get("sample_id"):
                    raise ValueError(
                        f"Missing sample_id at line {line_number}."
                    )

                records.append(record)

        expected_count = int(manifest.get("sample_count", -1))

        if len(records) != expected_count:
            raise ValueError(
                f"Test label count mismatch: "
                f"expected {expected_count}, got {len(records)}."
            )

        sample_ids = [str(r["sample_id"]) for r in records]

        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Duplicate sample_id in test labels.")

        logger.warning(
            "Locked HaluEval test labels accessed for final evaluation."
        )

        return records

    def to_dataframe(self, samples: List[DatasetSample]) -> pd.DataFrame:
        """Convert normalized DatasetSample objects to a Pandas DataFrame for UI & analysis."""
        rows = [s.to_dict() for s in samples]
        return pd.DataFrame(rows)

    def get_statistics(self, samples: List[DatasetSample]) -> Dict[str, Any]:
        """Compute summary statistics over normalized dataset samples."""
        if not samples:
            return {
                "total": 0,
                "total_groups": 0,
                "group_overlap_count": 0,
                "pending_count": 0,
                "image_count": 0,
                "label_counts": {},
                "split_counts": {},
                "source_counts": {},
                "missing_context_count": 0,
            }

        label_counts: Dict[str, int] = {}
        split_counts: Dict[str, int] = {}
        source_counts: Dict[str, int] = {}
        groups: set[str] = set()
        missing_context = 0
        pending_count = 0
        image_count = 0

        for s in samples:
            groups.add(s.group_id)
            label_counts[s.label.value] = label_counts.get(s.label.value, 0) + 1
            split_counts[s.split] = split_counts.get(s.split, 0) + 1
            source_counts[s.source_dataset] = source_counts.get(s.source_dataset, 0) + 1
            if not s.context.strip():
                missing_context += 1
            if s.prediction_status == "pending":
                pending_count += 1
            if s.image_path or s.modality == "image":
                image_count += 1

        overlap_count, _ = check_group_leakage(samples)
        return {
            "total": len(samples),
            "total_groups": len(groups),
            "group_overlap_count": overlap_count,
            "pending_count": pending_count,
            "image_count": image_count,
            "label_counts": label_counts,
            "split_counts": split_counts,
            "source_counts": source_counts,
            "missing_context_count": missing_context,
        }
