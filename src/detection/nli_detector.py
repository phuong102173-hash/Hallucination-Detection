"""NLI-based hallucination detector using DeBERTa-v3-MNLI or compatible NLI model."""

from __future__ import annotations

from typing import List, Optional

from config.config import AppConfig
from src.detection.base import BaseDetector, aggregate_claim_verdict, collect_top_evidence
from src.detection.factscore import _run_nli_pair
from src.models.model_manager import ModelManager
from src.retrieval.claim_extractor import ClaimExtractor
from src.retrieval.retriever import EvidenceRetriever
from src.schemas import (
    ClaimResult,
    DetectionRequest,
    EvidenceItem,
    MethodResult,
    MethodStatus,
    ReadinessStatus,
    Verdict,
)


class NLIDetector(BaseDetector):
    """Evaluates each factual claim against retrieved context premises via NLI."""

    method_name = "nli"
    display_name = "NLI (DeBERTa-v3)"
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
        rec = self.model_manager.get_record("nli")
        if self.model_manager.is_loaded("nli"):
            return ReadinessStatus(
                method_name=self.method_name,
                is_ready=True,
                reason=f"NLI ({rec.model_id}) đã sẵn sàng trên {rec.device}.",
                model_id=rec.model_id,
                device=rec.device,
            )
        reason = rec.last_error or (
            f"Mô hình NLI ({rec.model_id}) chưa được tải. "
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

    def _run_detection(self, request: DetectionRequest) -> MethodResult:
        if not request.context.strip():
            return MethodResult(
                method_name=self.method_name,
                display_name=self.display_name,
                status=MethodStatus.ERROR,
                verdict=Verdict.UNCERTAIN,
                hallucination_score=None,
                support_score=None,
                explanation="NLI cần ngữ cảnh (context) làm premise để suy luận.",
                error_message="Thiếu context đầu vào cho NLI detector.",
                model_id=self.model_manager.get_record("nli").model_id,
            )

        rec = self.model_manager.get_record("nli")
        top_k = int(self.config.get("detection.nli.top_k_evidence", 3))
        entail_thresh = float(self.config.get("detection.nli.entailment_threshold", 0.55))
        contra_thresh = float(self.config.get("detection.nli.contradiction_threshold", 0.55))

        emb_model = (
            self.model_manager.get_record("embedding").instance
            if self.model_manager.is_loaded("embedding")
            else None
        )
        retriever = EvidenceRetriever(embedding_model=emb_model)
        claims = self.claim_extractor.extract_claims(request.answer)

        claim_results: List[ClaimResult] = []
        for idx, claim in enumerate(claims, start=1):
            evidences = retriever.retrieve(
                query=claim,
                context=request.context,
                knowledge_chunks=request.knowledge_chunks,
                top_k=top_k,
            )
            if not evidences:
                evidences = [EvidenceItem(text=request.context, source="context", score=1.0, rank=1)]

            best_entail, best_contra, best_neutral = 0.0, 0.0, 0.0
            for ev in evidences:
                probs = _run_nli_pair(
                    rec.instance,
                    rec.tokenizer,
                    premise=ev.text,
                    hypothesis=claim,
                    device=rec.device,
                )
                best_entail = max(best_entail, probs["entailment"])
                best_contra = max(best_contra, probs["contradiction"])
                best_neutral = max(best_neutral, probs["neutral"])

            if best_contra >= contra_thresh and best_contra > best_entail:
                verdict = Verdict.CONTRADICTED
                h_score = round(best_contra, 4)
                s_score = round(1.0 - best_contra, 4)
                reason = f"NLI phân loại Contradiction (p={best_contra:.3f})."
            elif best_entail >= entail_thresh:
                verdict = Verdict.SUPPORTED
                h_score = round(1.0 - best_entail, 4)
                s_score = round(best_entail, 4)
                reason = f"NLI phân loại Entailment (p={best_entail:.3f})."
            elif best_neutral >= max(best_entail, best_contra):
                verdict = Verdict.NOT_SUPPORTED
                h_score = round(1.0 - best_entail, 4)
                s_score = round(best_entail, 4)
                reason = f"NLI phân loại Neutral / không đủ bằng chứng hỗ trợ (p={best_neutral:.3f})."
            else:
                verdict = Verdict.UNCERTAIN
                h_score = round(0.5 * (1.0 - best_entail + best_contra), 4)
                s_score = round(1.0 - h_score, 4)
                reason = "Xác suất NLI chưa vượt ngưỡng phân loại."

            claim_results.append(
                ClaimResult(
                    claim_id=idx,
                    claim_text=claim,
                    verdict=verdict,
                    hallucination_score=h_score,
                    support_score=s_score,
                    confidence=round(max(best_entail, best_contra, best_neutral), 4),
                    evidence=evidences,
                    reasoning=reason,
                    method_details={
                        "entailment": round(best_entail, 4),
                        "contradiction": round(best_contra, 4),
                        "neutral": round(best_neutral, 4),
                    },
                )
            )

        valid_h = [c.hallucination_score for c in claim_results if c.hallucination_score is not None]
        mean_h = round(sum(valid_h) / len(valid_h), 4) if valid_h else None
        mean_s = round(1.0 - mean_h, 4) if mean_h is not None else None
        overall_verdict = aggregate_claim_verdict(claim_results)

        return MethodResult(
            method_name=self.method_name,
            display_name=self.display_name,
            status=MethodStatus.COMPLETED,
            verdict=overall_verdict,
            hallucination_score=mean_h,
            support_score=mean_s,
            claims=claim_results,
            explanation=(
                f"NLI ({rec.model_id}) đã kiểm tra {len(claim_results)} claims; "
                f"support score trung bình = {mean_s:.4f}."
                if mean_s is not None
                else "Không có claim hợp lệ để suy luận NLI."
            ),
            evidence_summary=collect_top_evidence(claim_results),
            model_id=rec.model_id,
        )
