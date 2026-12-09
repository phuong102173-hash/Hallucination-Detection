"""Dataset manager for importing, inspecting, grouped splitting, and exporting datasets."""

from __future__ import annotations

import json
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
        """List all normalized datasets available in data/processed/."""
        entries: List[Dict[str, Any]] = []
        for file_path in sorted(self.processed_dir.glob("*.jsonl")):
            meta_path = file_path.with_suffix(".meta.json")
            meta: Dict[str, Any] = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    meta = {}
            entries.append(
                {
                    "name": file_path.name,
                    "path": str(file_path),
                    "size_kb": round(file_path.stat().st_size / 1024, 2),
                    "source_type": meta.get("source_type", "unknown"),
                    "total_samples": meta.get("total_samples"),
                    "total_groups": meta.get("total_groups"),
                    "pending_count": meta.get("pending_count", 0),
                    "image_count": meta.get("image_count", 0),
                    "group_overlap_count": meta.get("group_overlap_count", 0),
                    "label_distribution": meta.get("label_distribution", {}),
                    "split_distribution": meta.get("split_distribution", {}),
                }
            )
        return entries

    def load_processed(
        self,
        dataset_name: str,
        split: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[DatasetSample]:
        """Load a normalized dataset from data/processed/."""
        path = self.processed_dir / dataset_name
        loader = get_loader("custom")
        samples = loader.load(path)
        if split and split != "all":
            samples = [s for s in samples if s.split == split]
        if limit is not None:
            samples = samples[:limit]
        return samples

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
