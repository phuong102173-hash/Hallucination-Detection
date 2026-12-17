"""Unified DetectionEngine orchestrating all 5 hallucination detection methods."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

from config.config import AppConfig
from src.detection.base import BaseDetector
from src.detection.error_taxonomy import classify_error_types
from src.detection.factscore import FactScoreDetector
from src.detection.hhem_detector import HHEMDetector
from src.detection.llm_judge import LLMJudgeDetector
from src.detection.nli_detector import NLIDetector
from src.detection.selfcheckgpt import SelfCheckGPTDetector
from src.models.llm_providers import BaseLLMProvider
from src.models.model_manager import ModelManager
from src.retrieval.claim_extractor import ClaimExtractor
from src.schemas import (
    DetectionReport,
    DetectionRequest,
    MethodResult,
    MethodStatus,
    ReadinessStatus,
    Verdict,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

METHOD_ORDER = ["factscore", "selfcheckgpt", "hhem", "llm_judge", "nli"]


class DetectionEngine:
    """Coordinates enabled detection methods, aggregates consensus, and persists reports."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        model_manager: Optional[ModelManager] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
    ) -> None:
        self.config = config or AppConfig.load()
        self.model_manager = model_manager or ModelManager(self.config)
        self.claim_extractor = ClaimExtractor()

        self.detectors: Dict[str, BaseDetector] = {
            "factscore": FactScoreDetector(
                config=self.config,
                model_manager=self.model_manager,
                llm_provider=llm_provider,
            ),
            "selfcheckgpt": SelfCheckGPTDetector(
                config=self.config,
                model_manager=self.model_manager,
                llm_provider=llm_provider,
            ),
            "hhem": HHEMDetector(config=self.config, model_manager=self.model_manager),
            "llm_judge": LLMJudgeDetector(
                config=self.config,
                model_manager=self.model_manager,
                llm_provider=llm_provider,
            ),
            "nli": NLIDetector(config=self.config, model_manager=self.model_manager),
        }

    def is_method_enabled(self, method_name: str) -> bool:
        enabled_map = self.config.get("detection.enabled_methods", {}) or {}
        return bool(enabled_map.get(method_name, True))

    def set_method_enabled(self, method_name: str, enabled: bool) -> None:
        if method_name not in self.detectors:
            raise KeyError(f"Phương pháp không tồn tại: {method_name}")
        self.config.set(f"detection.enabled_methods.{method_name}", bool(enabled))

    def check_all_readiness(self) -> Dict[str, ReadinessStatus]:
        return {name: det.check_readiness() for name, det in self.detectors.items()}

    def run(
        self,
        request: DetectionRequest,
        methods: Optional[List[str]] = None,
    ) -> DetectionReport:
        """Execute selected & enabled detection methods on a unified DetectionRequest."""
        results: Dict[str, MethodResult] = {}

        for method_name in METHOD_ORDER:
            detector = self.detectors[method_name]
            if methods is not None and method_name not in methods:
                continue
            if methods is None and not self.is_method_enabled(method_name):
                results[method_name] = MethodResult(
                    method_name=method_name,
                    display_name=detector.display_name,
                    status=MethodStatus.DISABLED,
                    verdict=Verdict.UNCERTAIN,
                    hallucination_score=None,
                    support_score=None,
                    explanation=f"Phương pháp {detector.display_name} đang được tắt trong cấu hình.",
                )
                continue

            results[method_name] = detector.detect(request)

        consensus_verdict, consensus_score = self._compute_consensus(results)
        extracted_claims = self.claim_extractor.extract_claims(request.answer)
        max_claims = max(
            [len(r.claims) for r in results.values() if r.claims] + [len(extracted_claims)]
        )

        return DetectionReport(
            request_id=request.request_id,
            question=request.question,
            context=request.context,
            answer=request.answer,
            method_results=results,
            consensus_verdict=consensus_verdict,
            consensus_hallucination_score=consensus_score,
            total_claims=max_claims,
            metadata={
                "scenario_type": (request.metadata or {}).get("scenario_type", "qa"),
                "ensemble": self._build_ensemble_metadata(results),
                "error_taxonomy": classify_error_types(request, results),
            },
        )

    @staticmethod
    def _build_ensemble_metadata(results: Dict[str, MethodResult]) -> Dict[str, object]:
        """Expose transparent equal-weight voting and score aggregation details."""
        completed = [
            (name, result)
            for name, result in results.items()
            if result.status == MethodStatus.COMPLETED
        ]
        votes = Counter(result.verdict.value for _, result in completed)
        scores = [
            result.hallucination_score
            for _, result in completed
            if result.hallucination_score is not None
        ]
        return {
            "aggregation_method": "equal_weight_mean_and_majority_vote",
            "expected_methods": len(METHOD_ORDER),
            "completed_methods": len(completed),
            "method_votes": dict(votes),
            "method_scores": {
                name: result.hallucination_score
                for name, result in completed
                if result.hallucination_score is not None
            },
            "score_method": "arithmetic_mean_of_available_completed_scores",
            "score_count": len(scores),
            "excluded_methods": {
                name: result.status.value
                for name, result in results.items()
                if result.status != MethodStatus.COMPLETED
            },
            "tie_break_priority": [
                Verdict.CONTRADICTED.value,
                Verdict.NOT_SUPPORTED.value,
                Verdict.SUPPORTED.value,
                Verdict.UNCERTAIN.value,
            ],
        }

    @staticmethod
    def _compute_consensus(results: Dict[str, MethodResult]) -> tuple[Verdict, Optional[float]]:
        completed = [
            res
            for res in results.values()
            if res.status == MethodStatus.COMPLETED
        ]
        if not completed:
            return Verdict.UNCERTAIN, None

        scores = [
            res.hallucination_score
            for res in completed
            if res.hallucination_score is not None
        ]
        avg_score = round(sum(scores) / len(scores), 4) if scores else None

        verdict_counts = Counter(res.verdict for res in completed)
        # Priority tie-break: Contradicted > Not Supported > Supported > Uncertain
        priority = {
            Verdict.CONTRADICTED: 4,
            Verdict.NOT_SUPPORTED: 3,
            Verdict.SUPPORTED: 2,
            Verdict.UNCERTAIN: 1,
        }
        consensus_verdict = max(
            verdict_counts.keys(),
            key=lambda v: (verdict_counts[v], priority.get(v, 0)),
        )
        return consensus_verdict, avg_score
