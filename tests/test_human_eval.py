from __future__ import annotations

import pytest

from src.evaluation.human_eval import calculate_cohen_kappa, evaluate_annotation_records


def test_cohen_kappa_perfect_agreement():
    result = calculate_cohen_kappa(
        ["supported", "hallucinated", "uncertain"],
        ["supported", "hallucinated", "uncertain"],
    )
    assert result["cohen_kappa"] == 1.0
    assert result["observed_agreement"] == 1.0
    assert result["sample_count"] == 3


def test_cohen_kappa_disagreement():
    result = calculate_cohen_kappa(
        ["supported", "supported", "hallucinated", "hallucinated"],
        ["supported", "hallucinated", "supported", "hallucinated"],
    )
    assert result["observed_agreement"] == 0.5
    assert result["cohen_kappa"] == 0.0


def test_annotation_records_reject_duplicate_ids():
    rows = [
        {"sample_id": "x1", "annotator_a": "supported", "annotator_b": "supported"},
        {"sample_id": "x1", "annotator_a": "supported", "annotator_b": "supported"},
    ]
    with pytest.raises(ValueError, match="trùng"):
        evaluate_annotation_records(rows)
