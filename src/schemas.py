"""Unified input, output, and dataset schemas across all detection methods."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class Verdict(str, Enum):
    """Canonical four-way hallucination verdict.

    Explicitly separates missing evidence (NOT_SUPPORTED) from direct
    contradiction (CONTRADICTED) and insufficient information (UNCERTAIN).
    """

    SUPPORTED = "Supported"
    CONTRADICTED = "Contradicted"
    NOT_SUPPORTED = "Not Supported"
    UNCERTAIN = "Uncertain"

    @classmethod
    def from_str(cls, raw: str) -> "Verdict":
        normalized = (raw or "").strip().lower().replace("_", " ").replace("-", " ")
        mapping = {
            "supported": cls.SUPPORTED,
            "support": cls.SUPPORTED,
            "entailment": cls.SUPPORTED,
            "entailed": cls.SUPPORTED,
            "factual": cls.SUPPORTED,
            "consistent": cls.SUPPORTED,
            "contradicted": cls.CONTRADICTED,
            "contradiction": cls.CONTRADICTED,
            "refuted": cls.CONTRADICTED,
            "false": cls.CONTRADICTED,
            "not supported": cls.NOT_SUPPORTED,
            "unsupported": cls.NOT_SUPPORTED,
            "no evidence": cls.NOT_SUPPORTED,
            "neutral": cls.NOT_SUPPORTED,
            "uncertain": cls.UNCERTAIN,
            "unknown": cls.UNCERTAIN,
            "insufficient": cls.UNCERTAIN,
        }
        return mapping.get(normalized, cls.UNCERTAIN)

    def to_binary_hallucination(
        self,
        positive_verdicts: Optional[List[str]] = None,
    ) -> Optional[int]:
        """Map 4-way verdict to binary hallucination label (1 = hallucinated, 0 = factual).

        Returns None for UNCERTAIN when not explicitly included in positive_verdicts.
        """
        positives = set(positive_verdicts or [Verdict.CONTRADICTED.value, Verdict.NOT_SUPPORTED.value])
        if self.value in positives:
            return 1
        if self == Verdict.SUPPORTED:
            return 0
        return None


class MethodStatus(str, Enum):
    """Execution readiness and completion state of a detection method."""

    COMPLETED = "completed"
    NOT_READY = "not_ready"
    DISABLED = "disabled"
    ERROR = "error"


@dataclass
class ReadinessStatus:
    """Describes whether a detector has all required models/providers ready."""

    method_name: str
    is_ready: bool
    reason: str
    model_id: Optional[str] = None
    device: str = "cpu"
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceItem:
    """A single retrieved evidence passage or sentence supporting/refuting a claim."""

    text: str
    source: str = "context"
    score: float = 0.0
    rank: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimResult:
    """Verification outcome for a single atomic factual claim."""

    claim_id: int
    claim_text: str
    verdict: Verdict
    hallucination_score: Optional[float]
    support_score: Optional[float]
    confidence: Optional[float]
    evidence: List[EvidenceItem] = field(default_factory=list)
    reasoning: str = ""
    method_details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["verdict"] = self.verdict.value
        return data


@dataclass
class DetectionRequest:
    """Unified input payload sent to every detection method."""

    question: str
    context: str
    answer: str
    reference_samples: Optional[List[str]] = None
    knowledge_chunks: Optional[List[str]] = None
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not (self.answer or "").strip():
            raise ValueError("Câu trả lời của LLM (answer) không được để trống.")
        if not (self.question or "").strip() and not (self.context or "").strip():
            raise ValueError("Cần cung cấp ít nhất câu hỏi (question) hoặc ngữ cảnh (context).")


@dataclass
class MethodResult:
    """Standardized output returned by every detection module."""

    method_name: str
    display_name: str
    status: MethodStatus
    verdict: Verdict
    hallucination_score: Optional[float]
    support_score: Optional[float]
    claims: List[ClaimResult] = field(default_factory=list)
    explanation: str = ""
    evidence_summary: List[EvidenceItem] = field(default_factory=list)
    latency_ms: float = 0.0
    model_id: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method_name": self.method_name,
            "display_name": self.display_name,
            "status": self.status.value,
            "verdict": self.verdict.value,
            "hallucination_score": self.hallucination_score,
            "support_score": self.support_score,
            "claims": [c.to_dict() for c in self.claims],
            "explanation": self.explanation,
            "evidence_summary": [e.to_dict() for e in self.evidence_summary],
            "latency_ms": round(self.latency_ms, 2),
            "model_id": self.model_id,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }


@dataclass
class DetectionReport:
    """Aggregated report comparing multiple detection methods for a single request."""

    request_id: str
    question: str
    context: str
    answer: str
    method_results: Dict[str, MethodResult]
    consensus_verdict: Verdict
    consensus_hallucination_score: Optional[float]
    total_claims: int
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "question": self.question,
            "context": self.context,
            "answer": self.answer,
            "method_results": {k: v.to_dict() for k, v in self.method_results.items()},
            "consensus_verdict": self.consensus_verdict.value,
            "consensus_hallucination_score": self.consensus_hallucination_score,
            "total_claims": self.total_claims,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


@dataclass
class DatasetSample:
    """Normalized benchmark or custom dataset record."""

    sample_id: str
    source_dataset: str
    question: str
    context: str
    answer: str
    label: Verdict
    binary_label: Optional[int]  # 1 = hallucinated, 0 = factual/supported
    split: str = "unassigned"  # train | val | test | validation | image | non_image | unassigned
    group_id: str = ""
    prediction_status: str = "labeled"  # labeled | predicted | pending
    gt_answer: str = ""
    gt_answer_details: str = ""
    image_path: str = ""
    modality: str = "text"  # text | image | non_image
    claim_labels: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source_dataset": self.source_dataset,
            "question": self.question,
            "context": self.context,
            "answer": self.answer,
            "label": self.label.value,
            "binary_label": self.binary_label,
            "split": self.split,
            "group_id": self.group_id,
            "prediction_status": self.prediction_status,
            "gt_answer": self.gt_answer,
            "gt_answer_details": self.gt_answer_details,
            "image_path": self.image_path,
            "modality": self.modality,
            "claim_labels": self.claim_labels,
            "metadata": self.metadata,
        }
