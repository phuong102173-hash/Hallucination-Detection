from __future__ import annotations

from src.detection.error_taxonomy import classify_error_types
from src.schemas import (
    ClaimResult,
    DetectionRequest,
    EvidenceItem,
    MethodResult,
    MethodStatus,
    Verdict,
)


def _result(verdict: Verdict, evidence: str = "") -> MethodResult:
    claims = []
    if verdict is not None:
        claims.append(
            ClaimResult(
                claim_id=1,
                claim_text="Paris is the capital of France.",
                verdict=verdict,
                hallucination_score=0.9 if verdict == Verdict.CONTRADICTED else 0.1,
                support_score=0.1 if verdict == Verdict.CONTRADICTED else 0.9,
                confidence=0.9,
                evidence=[EvidenceItem(text=evidence)] if evidence else [],
            )
        )
    return MethodResult(
        method_name="nli",
        display_name="NLI",
        status=MethodStatus.COMPLETED,
        verdict=verdict or Verdict.UNCERTAIN,
        hallucination_score=0.9,
        support_score=0.1,
        claims=claims,
    )


def test_factual_error_requires_grounded_contradiction() -> None:
    request = DetectionRequest(
        question="What is the capital of France?",
        context="Paris is the capital of France.",
        answer="Lyon is the capital of France.",
    )
    report = classify_error_types(request, {"nli": _result(Verdict.CONTRADICTED, "Paris is the capital of France.")})
    assert report["categories"]["factual_error"]["status"] == "detected"


def test_not_supported_alone_is_not_factual_error() -> None:
    request = DetectionRequest(
        question="Who is the author?",
        context="The passage does not mention the author.",
        answer="Alex is the author.",
    )
    report = classify_error_types(request, {"nli": _result(Verdict.NOT_SUPPORTED, "The passage does not mention the author.")})
    assert report["categories"]["factual_error"]["status"] == "not_detected"


def test_summary_and_citation_need_their_source_metadata() -> None:
    request = DetectionRequest(
        question="Summarize the passage.",
        context="The original report says revenue declined in 2024.",
        answer="Revenue increased in 2024 [2].",
        metadata={
            "task_type": "summary",
            "source_text": "The original report says revenue declined in 2024.",
            "citation_sources": {"1": "Annual report"},
        },
    )
    report = classify_error_types(
        request,
        {"nli": _result(Verdict.CONTRADICTED, "The original report says revenue declined in 2024.")},
    )
    categories = report["categories"]
    assert categories["unfaithful_summary"]["status"] == "detected"
    assert categories["fabricated_citation"]["status"] == "detected"
    assert categories["fabricated_citation"]["unmatched_citation_ids"] == ["2"]
