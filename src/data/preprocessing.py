"""Data validation, cleaning, deduplication, grouped splitting, and export utilities."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.model_selection import train_test_split

from src.data.loaders import compute_group_id
from src.schemas import DatasetSample, Verdict
from src.utils.logger import get_logger

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
OFFICIAL_BENCHMARK_SPLITS = {"validation", "image", "non_image", "eval_only"}


def normalize_text(text: str) -> str:
    """Normalize Unicode NFC and collapse excessive whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", str(text))
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def sample_fingerprint(sample: DatasetSample) -> str:
    """Compute a deterministic hash for duplicate detection."""
    payload = "||".join(
        [
            normalize_text(sample.source_dataset).lower(),
            normalize_text(sample.question).lower(),
            normalize_text(sample.context).lower(),
            normalize_text(sample.answer).lower(),
            normalize_text(sample.image_path).lower(),
            normalize_text(sample.modality).lower(),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class ValidationReport:
    """Summary of dataset validation and preprocessing checks."""

    total_input: int
    valid_count: int
    missing_removed: int
    duplicates_removed: int
    unlabeled_count: int
    pending_count: int = 0
    image_count: int = 0
    group_count: int = 0
    label_distribution: Dict[str, int] = field(default_factory=dict)
    split_distribution: Dict[str, int] = field(default_factory=dict)
    issues: List[str] = field(default_factory=list)


@dataclass
class SplitReport:
    """Detailed audit report of grouped train/val/test splitting and leakage check."""

    total_groups: int
    total_samples: int
    label_distribution: Dict[str, int] = field(default_factory=dict)
    split_distribution: Dict[str, int] = field(default_factory=dict)
    split_ratios_actual: Dict[str, float] = field(default_factory=dict)
    group_overlap_count: int = 0
    overlapping_groups: List[str] = field(default_factory=list)
    stratified: bool = False
    preserved_official_splits: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_and_clean_samples(
    samples: List[DatasetSample],
    drop_missing_context: bool = False,
    deduplicate: bool = True,
) -> Tuple[List[DatasetSample], ValidationReport]:
    """Validate schema fields, preserve pending multimodal records, normalize text, and deduplicate."""
    seen_hashes: set[str] = set()
    cleaned: List[DatasetSample] = []
    missing_removed = 0
    duplicates_removed = 0
    unlabeled_count = 0
    pending_count = 0
    image_count = 0
    issues: List[str] = []

    for s in samples:
        q = normalize_text(s.question)
        c = normalize_text(s.context)
        a = normalize_text(s.answer)
        is_pending = s.prediction_status == "pending"

        if (not a and not is_pending) or (not q and not c and not s.image_path):
            missing_removed += 1
            continue
        if drop_missing_context and not c and not s.image_path:
            missing_removed += 1
            continue

        group_id = s.group_id or compute_group_id(
            source_dataset=s.source_dataset or "custom",
            question=q,
            context=c,
        )

        normalized_sample = DatasetSample(
            sample_id=s.sample_id,
            source_dataset=s.source_dataset or "custom",
            question=q,
            context=c,
            answer=a,
            label=s.label if isinstance(s.label, Verdict) else Verdict.from_str(str(s.label)),
            binary_label=s.binary_label,
            split=s.split or "unassigned",
            group_id=group_id,
            prediction_status=s.prediction_status or ("pending" if not a else "labeled"),
            gt_answer=normalize_text(s.gt_answer),
            gt_answer_details=normalize_text(s.gt_answer_details),
            image_path=s.image_path,
            modality=s.modality or ("image" if s.image_path else "text"),
            claim_labels=s.claim_labels,
            metadata=s.metadata,
        )

        if deduplicate:
            fp = sample_fingerprint(normalized_sample)
            if fp in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(fp)

        if normalized_sample.binary_label is None:
            unlabeled_count += 1
        if normalized_sample.prediction_status == "pending":
            pending_count += 1
        if normalized_sample.image_path or normalized_sample.modality == "image":
            image_count += 1

        cleaned.append(normalized_sample)

    if missing_removed:
        issues.append(f"Đã loại bỏ {missing_removed} mẫu thiếu dữ liệu đầu vào hợp lệ.")
    if duplicates_removed:
        issues.append(f"Đã loại bỏ {duplicates_removed} mẫu trùng lặp.")
    if pending_count:
        issues.append(f"Có {pending_count} mẫu đang ở trạng thái 'pending' (chưa có model_prediction).")
    if unlabeled_count:
        issues.append(f"Có {unlabeled_count} mẫu chưa có nhãn nhị phân (binary_label=None).")

    label_dist: Dict[str, int] = {}
    split_dist: Dict[str, int] = {}
    groups: set[str] = set()
    for item in cleaned:
        label_dist[item.label.value] = label_dist.get(item.label.value, 0) + 1
        split_dist[item.split] = split_dist.get(item.split, 0) + 1
        groups.add(item.group_id)

    report = ValidationReport(
        total_input=len(samples),
        valid_count=len(cleaned),
        missing_removed=missing_removed,
        duplicates_removed=duplicates_removed,
        unlabeled_count=unlabeled_count,
        pending_count=pending_count,
        image_count=image_count,
        group_count=len(groups),
        label_distribution=label_dist,
        split_distribution=split_dist,
        issues=issues,
    )
    return cleaned, report


def check_group_leakage(samples: List[DatasetSample]) -> Tuple[int, List[str]]:
    """Verify that no group_id appears in more than one split."""
    group_splits: Dict[str, set[str]] = defaultdict(set)
    for s in samples:
        gid = s.group_id or compute_group_id(s.source_dataset, s.question, s.context)
        if s.split and s.split != "unassigned":
            group_splits[gid].add(s.split)

    overlapping = sorted([gid for gid, splits in group_splits.items() if len(splits) > 1])
    return len(overlapping), overlapping


def grouped_split_dataset(
    samples: List[DatasetSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    preserve_official_splits: bool = True,
) -> Tuple[List[DatasetSample], SplitReport]:
    """Split samples by group_id into train/val/test with zero group leakage.

    Preserves official benchmark splits (TruthfulQA validation, HallusionBench image/non_image)
    when `preserve_official_splits` is True.
    """
    if not samples:
        return [], SplitReport(total_groups=0, total_samples=0)

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-4:
        raise ValueError("Tổng tỷ lệ train + val + test phải bằng 1.0")

    for s in samples:
        if not s.group_id:
            s.group_id = compute_group_id(s.source_dataset, s.question, s.context)

    notes: List[str] = []
    existing_splits = {s.split for s in samples}
    is_official = preserve_official_splits and (
        bool(existing_splits & OFFICIAL_BENCHMARK_SPLITS)
        or all(s.metadata.get("eval_only") for s in samples if s.metadata)
    )

    if is_official:
        notes.append(
            f"Giữ nguyên official split của benchmark ({sorted(existing_splits)}); không tự ý chia lại."
        )
        return samples, _build_split_report(
            samples=samples,
            stratified=False,
            preserved_official_splits=True,
            notes=notes,
        )

    grouped_items: Dict[str, List[DatasetSample]] = defaultdict(list)
    for s in samples:
        grouped_items[s.group_id].append(s)

    group_ids = sorted(grouped_items.keys())
    group_strata: List[str] = []
    for gid in group_ids:
        lbls = sorted({str(item.binary_label) for item in grouped_items[gid] if item.binary_label is not None})
        if not lbls:
            group_strata.append("unlabeled")
        elif len(lbls) == 1:
            group_strata.append(lbls[0])
        else:
            group_strata.append("mixed")

    if len(group_ids) < 3:
        for idx, gid in enumerate(group_ids):
            target = "train" if idx == 0 else "test"
            for item in grouped_items[gid]:
                item.split = target
        notes.append("Số group quá nhỏ (<3); không thể phân tầng, đã gán trực tiếp theo group.")
        return samples, _build_split_report(
            samples=samples,
            stratified=False,
            preserved_official_splits=False,
            notes=notes,
        )

    strata_counts = {st: group_strata.count(st) for st in set(group_strata)}
    can_stratify = len(strata_counts) > 1 and min(strata_counts.values()) >= 3
    if not can_stratify:
        notes.append("Không đủ mẫu tối thiểu ở mỗi stratum để stratify; thực hiện grouped random split để tránh rò rỉ dữ liệu.")

    holdout_ratio = val_ratio + test_ratio
    train_gids, holdout_gids = train_test_split(
        group_ids,
        test_size=holdout_ratio,
        random_state=random_seed,
        stratify=group_strata if can_stratify else None,
    )

    if val_ratio > 0 and test_ratio > 0 and len(holdout_gids) >= 2:
        holdout_strata = [group_strata[group_ids.index(g)] for g in holdout_gids]
        h_counts = {st: holdout_strata.count(st) for st in set(holdout_strata)}
        stratify_holdout = len(h_counts) > 1 and min(h_counts.values()) >= 2
        relative_test = test_ratio / holdout_ratio
        val_gids, test_gids = train_test_split(
            holdout_gids,
            test_size=relative_test,
            random_state=random_seed,
            stratify=holdout_strata if stratify_holdout else None,
        )
    elif val_ratio == 0:
        val_gids, test_gids = [], holdout_gids
    else:
        val_gids, test_gids = holdout_gids, []

    for gid in train_gids:
        for item in grouped_items[gid]:
            item.split = "train"
    for gid in val_gids:
        for item in grouped_items[gid]:
            item.split = "val"
    for gid in test_gids:
        for item in grouped_items[gid]:
            item.split = "test"

    return samples, _build_split_report(
        samples=samples,
        stratified=can_stratify,
        preserved_official_splits=False,
        notes=notes,
    )


def _build_split_report(
    samples: List[DatasetSample],
    stratified: bool,
    preserved_official_splits: bool,
    notes: List[str],
) -> SplitReport:
    label_dist: Dict[str, int] = {}
    split_dist: Dict[str, int] = {}
    groups: set[str] = set()
    for s in samples:
        groups.add(s.group_id)
        label_dist[s.label.value] = label_dist.get(s.label.value, 0) + 1
        split_dist[s.split] = split_dist.get(s.split, 0) + 1

    total = len(samples) or 1
    ratios = {k: round(v / total, 4) for k, v in split_dist.items()}
    overlap_count, overlapping_groups = check_group_leakage(samples)
    return SplitReport(
        total_groups=len(groups),
        total_samples=len(samples),
        label_distribution=label_dist,
        split_distribution=split_dist,
        split_ratios_actual=ratios,
        group_overlap_count=overlap_count,
        overlapping_groups=overlapping_groups,
        stratified=stratified,
        preserved_official_splits=preserved_official_splits,
        notes=notes,
    )


def split_dataset(
    samples: List[DatasetSample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    preserve_official_splits: bool = True,
) -> List[DatasetSample]:
    """Grouped split wrapper returning normalized DatasetSample list."""
    splitted, _ = grouped_split_dataset(
        samples=samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
        preserve_official_splits=preserve_official_splits,
    )
    return splitted


def export_samples(samples: List[DatasetSample], output_path: str | Path) -> Path:
    """Export normalized DatasetSample list to JSONL, JSON, or CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        with path.open("w", encoding="utf-8") as fh:
            for item in samples:
                fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    elif suffix == ".json":
        with path.open("w", encoding="utf-8") as fh:
            json.dump([item.to_dict() for item in samples], fh, ensure_ascii=False, indent=2)
    elif suffix == ".csv":
        fieldnames = [
            "sample_id",
            "source_dataset",
            "question",
            "context",
            "answer",
            "label",
            "binary_label",
            "split",
            "group_id",
            "prediction_status",
            "gt_answer",
            "gt_answer_details",
            "image_path",
            "modality",
            "claim_labels",
            "metadata",
        ]
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for item in samples:
                row = item.to_dict()
                row["claim_labels"] = json.dumps(row["claim_labels"], ensure_ascii=False)
                row["metadata"] = json.dumps(row["metadata"], ensure_ascii=False)
                writer.writerow(row)
    else:
        raise ValueError(f"Định dạng xuất không hỗ trợ: {suffix}")

    logger.info("Exported %d normalized samples to %s", len(samples), path)
    return path
