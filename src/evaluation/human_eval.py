"""Human annotation agreement metrics for hallucination evaluation."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence

from sklearn.metrics import cohen_kappa_score, confusion_matrix


VALID_LABELS = {"supported", "hallucinated", "uncertain"}


def calculate_cohen_kappa(
    annotator_a: Sequence[str],
    annotator_b: Sequence[str],
) -> Dict[str, Any]:
    """Calculate inter-annotator agreement on aligned, independently labeled items."""
    if len(annotator_a) != len(annotator_b):
        raise ValueError("Hai annotator phải gán nhãn cùng số lượng mẫu.")
    if not annotator_a:
        raise ValueError("Cần ít nhất một mẫu đã được hai annotator gán nhãn.")

    a = [str(label).strip().lower() for label in annotator_a]
    b = [str(label).strip().lower() for label in annotator_b]
    invalid = sorted((set(a) | set(b)) - VALID_LABELS)
    if invalid:
        raise ValueError(f"Nhãn không hợp lệ: {invalid}. Nhãn cho phép: {sorted(VALID_LABELS)}")

    labels = ["supported", "hallucinated", "uncertain"]
    kappa = float(cohen_kappa_score(a, b, labels=labels))
    agreement = sum(x == y for x, y in zip(a, b)) / len(a)
    return {
        "sample_count": len(a),
        "observed_agreement": round(agreement, 4),
        "cohen_kappa": None if kappa != kappa else round(kappa, 4),
        "labels": labels,
        "confusion_matrix": confusion_matrix(a, b, labels=labels).tolist(),
        "annotator_a_distribution": dict(Counter(a)),
        "annotator_b_distribution": dict(Counter(b)),
    }


def evaluate_annotation_records(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate records with sample_id, annotator_a, annotator_b and compute agreement."""
    rows = list(records)
    if not rows:
        raise ValueError("Tệp annotation không có bản ghi.")
    sample_ids = [str(row.get("sample_id", "")).strip() for row in rows]
    if any(not sample_id for sample_id in sample_ids):
        raise ValueError("Mỗi bản ghi phải có sample_id.")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample_id bị trùng; mỗi mẫu chỉ được xuất hiện một lần.")
    return calculate_cohen_kappa(
        [row.get("annotator_a", "") for row in rows],
        [row.get("annotator_b", "") for row in rows],
    )
