from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.detection.hhem_detector import HHEMDetector


class _FakeHHEM:
    def __init__(self, score: float) -> None:
        self.score = score

    def predict(self, pairs):
        assert pairs == [("source evidence", "generated claim")]
        return [self.score]


class _FakeModelManager:
    def __init__(self, score: float) -> None:
        self.record = SimpleNamespace(
            instance=_FakeHHEM(score),
            tokenizer=None,
            device="cpu",
        )

    def get_record(self, key: str):
        assert key == "hhem"
        return self.record


@pytest.mark.parametrize(
    ("raw_consistency_score", "expected_consistency"),
    [
        (0.7807, 0.7807),  # supported claim
        (0.0023, 0.0023),  # unsupported / hallucinated claim
    ],
)
def test_hhem_predict_score_is_used_as_consistency(
    raw_consistency_score: float,
    expected_consistency: float,
) -> None:
    detector = HHEMDetector.__new__(HHEMDetector)
    detector.model_manager = _FakeModelManager(raw_consistency_score)

    score = detector._score_pair("source evidence", "generated claim")

    assert score == pytest.approx(expected_consistency)
