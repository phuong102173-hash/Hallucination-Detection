"""Data pipeline and dataset management package."""

from src.data.dataset_manager import DatasetManager
from src.data.loaders import (
    BaseDatasetLoader,
    HallusionBenchLoader,
    HaluEvalLoader,
    TruthfulQALoader,
    UnifiedCustomLoader,
    compute_group_id,
    get_loader,
)
from src.data.preprocessing import (
    SplitReport,
    ValidationReport,
    check_group_leakage,
    export_samples,
    grouped_split_dataset,
    normalize_text,
    split_dataset,
    validate_and_clean_samples,
)

__all__ = [
    "BaseDatasetLoader",
    "DatasetManager",
    "HallusionBenchLoader",
    "HaluEvalLoader",
    "SplitReport",
    "TruthfulQALoader",
    "UnifiedCustomLoader",
    "ValidationReport",
    "check_group_leakage",
    "compute_group_id",
    "export_samples",
    "get_loader",
    "grouped_split_dataset",
    "normalize_text",
    "split_dataset",
    "validate_and_clean_samples",
]
