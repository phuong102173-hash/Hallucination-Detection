"""HHEM-2.1 (Hughes Hallucination Evaluation Model) adapter."""

from __future__ import annotations

from typing import List, Optional

import torch

from config.config import AppConfig
from src.detection.base import BaseDetector
from src.models.model_manager import ModelManager
from src.retrieval.claim_extractor import ClaimExtractor
from src.schemas import (
    ClaimResult,
    DetectionRequest,
    EvidenceItem,
    MethodResult,
    MethodStatus,
    ReadinessStatus,
    Verdict,
)


class HHEMDetector(BaseDetector):
    """Integrates Vectara HHEM-2.1 for source-answer consistency scoring."""

    method_name = "hhem"
    display_name = "HHEM-2.1"
    requires_model = True

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.config = config or AppConfig.load()
        self.model_manager = model_manager or ModelManager(self.config)
        self.claim_extractor = ClaimExtractor()

    def check_readiness(self) -> ReadinessStatus:
        rec = self.model_manager.get_record("hhem")
        if self.model_manager.is_loaded("hhem"):
            return ReadinessStatus(
                method_name=self.method_name,
                is_ready=True,
                reason=f"HHEM-2.1 ({rec.model_id}) đã sẵn sàng trên {rec.device}.",
                model_id=rec.model_id,
                device=rec.device,
            )
        reason = rec.last_error or (
            f"Mô hình HHEM-2.1 ({rec.model_id}) chưa được tải. "
            "Hãy tải mô hình trong trang Model Management hoặc chạy trên Kaggle."
        )
        return ReadinessStatus(
            method_name=self.method_name,
            is_ready=False,
            reason=reason,
            model_id=rec.model_id,
            device=rec.device,
            details={"status": rec.status, "has_local_files": rec.has_local_files()},
        )

    @staticmethod
    def _resolve_consistency_index(model: object, num_classes: int) -> int:
        """Resolve which logit index corresponds to 'consistent/factual' using id2label."""
        cfg = getattr(model, "config", None)
        id2label = getattr(cfg, "id2label", None) if cfg is not None else None
        if isinstance(id2label, dict) and id2label:
            for raw_idx, raw_name in id2label.items():
                name = str(raw_name).strip().lower()
                if any(tok in name for tok in ("consistent", "factual", "entail", "supported")) and "inconsistent" not in name:
                    return int(raw_idx)
            for raw_idx, raw_name in id2label.items():
                name = str(raw_name).strip().lower()
                if any(tok in name for tok in ("inconsistent", "hallucinat", "contradict", "unsupported")):
                    other = [int(k) for k in id2label.keys() if int(k) != int(raw_idx)]
                    if other:
                        return other[0]
            # Standard HHEM binary config uses LABEL_1 = consistent, LABEL_0 = hallucinated
            if any(str(v).upper() == "LABEL_1" for v in id2label.values()) and num_classes >= 2:
                for raw_idx, raw_name in id2label.items():
                    if str(raw_name).upper() == "LABEL_1":
                        return int(raw_idx)
        raise ValueError(
            "Không xác định được nhãn consistency trong model.config.id2label của HHEM."
        )

    def _score_pair(self, premise: str, hypothesis: str) -> float:
        """Return consistency score in [0, 1] (premise=evidence, hypothesis=answer/claim)."""
        rec = self.model_manager.get_record("hhem")
        model = rec.instance
        tokenizer = rec.tokenizer

        if hasattr(model, "predict"):
            # Vectara HHEM predict() returns hallucination probability:
            # higher means less consistent with the source. Convert to consistency.
            scores = model.predict([(premise, hypothesis)])
            hallucination_probability = float(scores[0])
            consistency = 1.0 - hallucination_probability
            return max(0.0, min(1.0, consistency))

        inputs = tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(rec.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[0]
            if logits.numel() == 1:
                consistency = float(torch.sigmoid(logits[0]).item())
            else:
                probs = torch.softmax(logits, dim=-1)
                pos_idx = self._resolve_consistency_index(model, probs.numel())
                consistency = float(probs[pos_idx].item())
        return max(0.0, min(1.0, consistency))

    def _run_detection(self, request: DetectionRequest) -> MethodResult:
        if not request.context.strip():
            return MethodResult(
                method_name=self.method_name,
                display_name=self.display_name,
                status=MethodStatus.ERROR,
                verdict=Verdict.UNCERTAIN,
                hallucination_score=None,
                support_score=None,
                explanation="HHEM-2.1 yêu cầu có ngữ cảnh nguồn (context) để đo độ nhất quán.",
                error_message="Thiếu context đầu vào cho HHEM-2.1.",
                model_id=self.model_manager.get_record("hhem").model_id,
            )

        threshold = float(self.config.get("detection.hhem.hallucination_threshold", 0.50))
        consistency = round(self._score_pair(request.context, request.answer), 4)
        hallucination_score = round(1.0 - consistency, 4)

        claims = self.claim_extractor.extract_claims(request.answer)
        claim_results: List[ClaimResult] = []
        for idx, claim in enumerate(claims, start=1):
            c_consistency = round(self._score_pair(request.context, claim), 4)
            c_hall = round(1.0 - c_consistency, 4)
            if c_hall >= threshold + 0.15:
                c_verdict = Verdict.CONTRADICTED
            elif c_hall >= threshold:
                c_verdict = Verdict.NOT_SUPPORTED
            elif c_consistency >= 0.6:
                c_verdict = Verdict.SUPPORTED
            else:
                c_verdict = Verdict.UNCERTAIN

            claim_results.append(
                ClaimResult(
                    claim_id=idx,
                    claim_text=claim,
                    verdict=c_verdict,
                    hallucination_score=c_hall,
                    support_score=c_consistency,
                    confidence=round(max(c_consistency, c_hall), 4),
                    evidence=[EvidenceItem(text=request.context[:400], source="context", score=c_consistency, rank=1)],
                    reasoning=f"HHEM-2.1 consistency score = {c_consistency:.4f}.",
                )
            )

        overall_verdict = (
            Verdict.CONTRADICTED
            if hallucination_score >= threshold + 0.15
            else (
                Verdict.NOT_SUPPORTED
                if hallucination_score >= threshold
                else Verdict.SUPPORTED
            )
        )
        rec = self.model_manager.get_record("hhem")
        return MethodResult(
            method_name=self.method_name,
            display_name=self.display_name,
            status=MethodStatus.COMPLETED,
            verdict=overall_verdict,
            hallucination_score=hallucination_score,
            support_score=consistency,
            claims=claim_results,
            explanation=(
                f"HHEM-2.1 đánh giá độ nhất quán nguồn-đáp án đạt {consistency:.4f} "
                f"(hallucination score = {hallucination_score:.4f}, ngưỡng = {threshold:.2f})."
            ),
            evidence_summary=[
                EvidenceItem(text=request.context[:500], source="context", score=consistency, rank=1)
            ],
            model_id=rec.model_id,
        )
