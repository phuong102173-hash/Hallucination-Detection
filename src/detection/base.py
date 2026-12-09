"""Base detector interface and shared aggregation helpers."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from src.schemas import (
    ClaimResult,
    DetectionRequest,
    EvidenceItem,
    MethodResult,
    MethodStatus,
    ReadinessStatus,
    Verdict,
)


def aggregate_claim_verdict(
    claims: List[ClaimResult],
    hallucination_threshold: float = 0.5,
) -> Verdict:
    """Derive an overall answer-level verdict from individual claim verdicts."""
    if not claims:
        return Verdict.UNCERTAIN

    verdicts = [c.verdict for c in claims]
    if Verdict.CONTRADICTED in verdicts:
        return Verdict.CONTRADICTED
    if all(v == Verdict.SUPPORTED for v in verdicts):
        return Verdict.SUPPORTED
    if all(v == Verdict.UNCERTAIN for v in verdicts):
        return Verdict.UNCERTAIN

    scores = [c.hallucination_score for c in claims if c.hallucination_score is not None]
    if scores:
        mean_score = sum(scores) / len(scores)
        if mean_score >= hallucination_threshold:
            if Verdict.NOT_SUPPORTED in verdicts:
                return Verdict.NOT_SUPPORTED
            return Verdict.CONTRADICTED
        if Verdict.NOT_SUPPORTED in verdicts and verdicts.count(Verdict.NOT_SUPPORTED) > verdicts.count(Verdict.SUPPORTED):
            return Verdict.NOT_SUPPORTED
        return Verdict.SUPPORTED

    return Verdict.NOT_SUPPORTED if Verdict.NOT_SUPPORTED in verdicts else Verdict.UNCERTAIN


def collect_top_evidence(claims: List[ClaimResult], max_items: int = 5) -> List[EvidenceItem]:
    """Collect deduplicated top evidence items across claims."""
    seen: set[str] = set()
    collected: List[EvidenceItem] = []
    for claim in claims:
        for ev in claim.evidence:
            key = ev.text.strip().lower()
            if key and key not in seen:
                seen.add(key)
                collected.append(ev)
                if len(collected) >= max_items:
                    return collected
    return collected


class BaseDetector(ABC):
    """Abstract base class ensuring identical input/output contract across all 5 methods."""

    method_name: str = "base"
    display_name: str = "Base Detector"
    requires_model: bool = False

    @abstractmethod
    def check_readiness(self) -> ReadinessStatus:
        """Check whether required models or providers are loaded and ready."""

    @abstractmethod
    def _run_detection(self, request: DetectionRequest) -> MethodResult:
        """Execute the core detection algorithm."""

    def detect(self, request: DetectionRequest) -> MethodResult:
        """Validate request, check readiness, measure latency, and handle runtime failures safely."""
        start = time.perf_counter()
        try:
            request.validate()
        except ValueError as exc:
            return self._build_error_result(
                status=MethodStatus.ERROR,
                message=str(exc),
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )

        readiness = self.check_readiness()
        if not readiness.is_ready:
            return MethodResult(
                method_name=self.method_name,
                display_name=self.display_name,
                status=MethodStatus.NOT_READY,
                verdict=Verdict.UNCERTAIN,
                hallucination_score=None,
                support_score=None,
                explanation=readiness.reason,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                model_id=readiness.model_id,
                error_message=readiness.reason,
                metadata={"readiness": readiness.details},
            )

        try:
            result = self._run_detection(request)
            result.latency_ms = (time.perf_counter() - start) * 1000.0
            return result
        except Exception as exc:
            return self._build_error_result(
                status=MethodStatus.ERROR,
                message=f"Lỗi thực thi {self.display_name}: {exc}",
                latency_ms=(time.perf_counter() - start) * 1000.0,
                model_id=readiness.model_id,
            )

    def _build_error_result(
        self,
        status: MethodStatus,
        message: str,
        latency_ms: float,
        model_id: Optional[str] = None,
    ) -> MethodResult:
        return MethodResult(
            method_name=self.method_name,
            display_name=self.display_name,
            status=status,
            verdict=Verdict.UNCERTAIN,
            hallucination_score=None,
            support_score=None,
            explanation=message,
            latency_ms=latency_ms,
            model_id=model_id,
            error_message=message,
        )
