"""FactScore detector: atomic fact decomposition, evidence retrieval, and per-fact verification."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import torch

from config.config import AppConfig
from src.detection.base import BaseDetector, aggregate_claim_verdict, collect_top_evidence
from src.models.llm_providers import BaseLLMProvider, create_llm_provider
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

_WORD_RE = re.compile(r"[a-zA-Z0-9À-ỹ]+", re.UNICODE)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_NEGATION_WORDS = {
    "no", "not", "never", "neither", "nor", "none", "nothing", "nowhere",
    "without", "cannot", "can't", "didn't", "doesn't", "don't", "isn't",
    "wasn't", "weren't", "won't", "haven't", "hasn't",
    "không", "chưa", "chẳng", "không phải", "không có",
}
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "that",
    "this", "it", "and", "or", "là", "của", "và", "trong", "tại", "với", "cho",
}
_ANTONYM_PAIRS = [
    ({"increase", "rose", "grew", "higher", "tăng"}, {"decrease", "fell", "dropped", "lower", "giảm"}),
    ({"true", "correct", "yes", "đúng"}, {"false", "incorrect", "no", "sai"}),
    ({"before", "trước"}, {"after", "sau"}),
    ({"first", "đầu tiên"}, {"last", "cuối cùng"}),
    ({"alive", "living", "còn sống"}, {"dead", "died", "deceased", "qua đời", "chết"}),
]


def _content_tokens(text: str) -> set[str]:
    tokens = [t.lower() for t in _WORD_RE.findall(text or "")]
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _has_negation(text: str) -> bool:
    lowered = f" {(text or '').lower()} "
    for word in _NEGATION_WORDS:
        if f" {word} " in lowered or lowered.startswith(f"{word} "):
            return True
    return False


class FactScoreDetector(BaseDetector):
    """Implements FactScore: atomic decomposition -> retrieval -> fact verification -> factual precision."""

    method_name = "factscore"
    display_name = "FactScore"
    requires_model = False

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        model_manager: Optional[ModelManager] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
    ) -> None:
        self.config = config or AppConfig.load()
        self.model_manager = model_manager or ModelManager(self.config)
        self._explicit_provider = llm_provider
        self.claim_extractor = ClaimExtractor()

    def _get_llm_provider(self) -> BaseLLMProvider:
        if self._explicit_provider is not None:
            return self._explicit_provider
        return create_llm_provider(self.config, self.model_manager)

    def _active_backend(self) -> str:
        requested = str(self.config.get("detection.factscore.verifier_backend", "auto")).lower()
        require_neural = bool(self.config.get("detection.factscore.require_neural_verifier", True))
        if requested == "auto":
            if self.model_manager.is_loaded("nli"):
                return "nli"
            llm_ok, _ = self._get_llm_provider().is_available()
            if llm_ok:
                return "llm"
            return "nli" if require_neural else "retrieval_lexical_fallback"
        if requested == "retrieval_lexical":
            return "retrieval_lexical_fallback"
        return requested

    def check_readiness(self) -> ReadinessStatus:
        require_neural = bool(self.config.get("detection.factscore.require_neural_verifier", True))
        backend = self._active_backend()

        if backend == "nli" and not self.model_manager.is_loaded("nli"):
            rec = self.model_manager.get_record("nli")
            return ReadinessStatus(
                method_name=self.method_name,
                is_ready=False,
                reason=(
                    f"FactScore cần mô hình NLI ({rec.model_id}) nhưng model chưa được tải. "
                    "Hãy tải NLI trong trang Quản lý Mô hình."
                ),
                model_id=rec.model_id,
                device=rec.device,
                details={"verifier_backend": "nli", "is_fallback": False},
            )

        if backend == "llm":
            llm_ok, llm_reason = self._get_llm_provider().is_available()
            if not llm_ok:
                return ReadinessStatus(
                    method_name=self.method_name,
                    is_ready=False,
                    reason=f"FactScore cần LLM verifier nhưng chưa sẵn sàng: {llm_reason}",
                    model_id="llm",
                    device=self.model_manager.resolve_device(),
                )

        is_fallback = backend == "retrieval_lexical_fallback"
        if require_neural and is_fallback:
            return ReadinessStatus(
                method_name=self.method_name,
                is_ready=False,
                reason=(
                    "FactScore đang bật chế độ bắt buộc neural verifier; "
                    "retrieval-lexical fallback không được phép dùng làm kết quả AI."
                ),
                model_id="neural_verifier_required",
                device=self.model_manager.resolve_device(),
                details={"verifier_backend": backend, "is_fallback": True},
            )

        model_id = (
            self.model_manager.get_record("nli").model_id
            if backend == "nli"
            else ("llm_verifier" if backend == "llm" else "retrieval-lexical-fallback")
        )
        mode_desc = (
            "Chế độ retrieval-lexical fallback (không phải FactScore neural đầy đủ)"
            if is_fallback
            else f"Chế độ xác minh bằng mô hình: {backend}"
        )
        return ReadinessStatus(
            method_name=self.method_name,
            is_ready=True,
            reason=f"FactScore sẵn sàng: {mode_desc}.",
            model_id=model_id,
            device=self.model_manager.resolve_device(),
            details={"verifier_backend": backend, "is_fallback": is_fallback},
        )

    def _get_retriever(self) -> EvidenceRetriever:
        emb_model = (
            self.model_manager.get_record("embedding").instance
            if self.model_manager.is_loaded("embedding")
            else None
        )
        ret_cfg = self.config.settings.get("retrieval", {})
        return EvidenceRetriever(
            chunk_size_sentences=int(ret_cfg.get("chunk_size_sentences", 2)),
            bm25_k1=float(ret_cfg.get("bm25_k1", 1.5)),
            bm25_b=float(ret_cfg.get("bm25_b", 0.75)),
            dense_weight=float(ret_cfg.get("dense_weight", 0.5)),
            sparse_weight=float(ret_cfg.get("sparse_weight", 0.5)),
            embedding_model=emb_model,
        )

    def _run_detection(self, request: DetectionRequest) -> MethodResult:
        top_k = int(self.config.get("detection.factscore.top_k_evidence", 3))
        backend = self._active_backend()
        retriever = self._get_retriever()

        atomic_facts = self.claim_extractor.extract_claims(request.answer)
        if not atomic_facts:
            return MethodResult(
                method_name=self.method_name,
                display_name=self.display_name,
                status=MethodStatus.COMPLETED,
                verdict=Verdict.UNCERTAIN,
                hallucination_score=None,
                support_score=None,
                explanation="Không tách được atomic fact nào từ câu trả lời.",
                model_id=backend,
            )

        claim_results: List[ClaimResult] = []
        for idx, fact in enumerate(atomic_facts, start=1):
            evidence = retriever.retrieve(
                query=fact,
                context=request.context,
                knowledge_chunks=request.knowledge_chunks,
                top_k=top_k,
            )
            if backend == "nli":
                claim_res = self._verify_with_nli(idx, fact, evidence)
            elif backend == "llm":
                claim_res = self._verify_with_llm(idx, fact, evidence)
            else:
                claim_res = self._verify_with_retrieval_lexical(idx, fact, evidence)
            claim_results.append(claim_res)

        supported_count = sum(1 for c in claim_results if c.verdict == Verdict.SUPPORTED)
        contradicted_count = sum(1 for c in claim_results if c.verdict == Verdict.CONTRADICTED)
        not_supported_count = sum(1 for c in claim_results if c.verdict == Verdict.NOT_SUPPORTED)
        uncertain_count = sum(1 for c in claim_results if c.verdict == Verdict.UNCERTAIN)

        # Preserve the verifier's calibrated per-claim scores. Counting every
        # Uncertain claim as unsupported inflated the answer-level score to 1.0.
        factual_precision = round(
            sum(float(c.support_score or 0.0) for c in claim_results) / len(claim_results), 4
        )
        hallucination_score = round(
            sum(float(c.hallucination_score if c.hallucination_score is not None else 0.5)
                for c in claim_results) / len(claim_results),
            4,
        )
        overall_verdict = aggregate_claim_verdict(
            claim_results,
            hallucination_threshold=float(self.config.get("detection.hallucination_threshold", 0.5)),
        )

        is_fallback = backend == "retrieval_lexical_fallback"
        mode_note = (
            " [Chế độ retrieval-lexical fallback gần đúng, chưa tải NLI/LLM]"
            if is_fallback
            else f" [Chế độ xác minh đầy đủ: {backend}]"
        )
        explanation = (
            f"FactScore tách được {len(claim_results)} atomic facts{mode_note}: "
            f"{supported_count} Supported, {contradicted_count} Contradicted, "
            f"{not_supported_count} Not Supported, {uncertain_count} Uncertain. Mean support score = {factual_precision:.2%}."
        )

        return MethodResult(
            method_name=self.method_name,
            display_name=self.display_name,
            status=MethodStatus.COMPLETED,
            verdict=overall_verdict,
            hallucination_score=hallucination_score,
            support_score=factual_precision,
            claims=claim_results,
            explanation=explanation,
            evidence_summary=collect_top_evidence(claim_results),
            model_id=backend,
            metadata={
                "factual_precision": factual_precision,
                "total_facts": len(claim_results),
                "supported_facts": supported_count,
                "contradicted_facts": contradicted_count,
                "not_supported_facts": not_supported_count,
                "uncertain_facts": uncertain_count,
                "verifier_backend": backend,
                "is_fallback": is_fallback,
            },
        )

    def _verify_with_llm(
        self,
        claim_id: int,
        fact: str,
        evidence: List[EvidenceItem],
    ) -> ClaimResult:
        if not evidence:
            return ClaimResult(
                claim_id=claim_id,
                claim_text=fact,
                verdict=Verdict.NOT_SUPPORTED,
                hallucination_score=0.85,
                support_score=0.15,
                confidence=0.75,
                evidence=[],
                reasoning="Không có bằng chứng truy xuất để LLM xác minh fact.",
            )
        provider = self._get_llm_provider()
        ev_block = "\n".join(f"[{i+1}] {e.text}" for i, e in enumerate(evidence))
        prompt = (
            f"Evidence:\n{ev_block}\n\n"
            f"Claim:\n{fact}\n\n"
            "Classify the Claim against ONLY the Evidence into Supported, Contradicted, "
            "Not Supported, or Uncertain. Reply with JSON: "
            '{"verdict": "...", "reasoning": "..."}'
        )
        raw = provider.generate(prompt=prompt, temperature=0.0, max_tokens=200)
        import json as _json

        verdict = Verdict.UNCERTAIN
        reasoning = raw.strip()
        try:
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end > start:
                parsed = _json.loads(raw[start : end + 1])
                verdict = Verdict.from_str(str(parsed.get("verdict", "Uncertain")))
                reasoning = str(parsed.get("reasoning") or reasoning)
        except Exception:
            for candidate in ("Contradicted", "Not Supported", "Supported"):
                if candidate.lower() in raw.lower():
                    verdict = Verdict.from_str(candidate)
                    break

        if verdict == Verdict.SUPPORTED:
            h_score, s_score = 0.0, 1.0
        elif verdict in {Verdict.CONTRADICTED, Verdict.NOT_SUPPORTED}:
            h_score, s_score = 1.0, 0.0
        else:
            h_score, s_score = 0.5, 0.5

        return ClaimResult(
            claim_id=claim_id,
            claim_text=fact,
            verdict=verdict,
            hallucination_score=h_score,
            support_score=s_score,
            confidence=0.85 if verdict != Verdict.UNCERTAIN else 0.5,
            evidence=evidence,
            reasoning=reasoning,
            method_details={"backend": "llm"},
        )

    def _verify_with_retrieval_lexical(
        self,
        claim_id: int,
        fact: str,
        evidence: List[EvidenceItem],
    ) -> ClaimResult:
        support_thresh = float(self.config.get("detection.factscore.support_threshold", 0.45))

        if not evidence:
            return ClaimResult(
                claim_id=claim_id,
                claim_text=fact,
                verdict=Verdict.NOT_SUPPORTED,
                hallucination_score=0.85,
                support_score=0.15,
                confidence=0.80,
                evidence=[],
                reasoning="Không có ngữ cảnh hoặc bằng chứng truy xuất được để xác minh fact này.",
            )

        best_ev = evidence[0]
        fact_tokens = _content_tokens(fact)
        ev_tokens = _content_tokens(best_ev.text)
        token_recall = len(fact_tokens & ev_tokens) / max(len(fact_tokens), 1)

        fact_nums = set(_NUMBER_RE.findall(fact))
        ev_nums = set(_NUMBER_RE.findall(best_ev.text))
        numeric_conflict = bool(fact_nums and ev_nums and not fact_nums.issubset(ev_nums) and token_recall >= 0.35)

        neg_conflict = (_has_negation(fact) != _has_negation(best_ev.text)) and token_recall >= 0.40
        antonym_conflict = False
        if token_recall >= 0.25:
            for pos_set, neg_set in _ANTONYM_PAIRS:
                if ((fact_tokens & pos_set) and (ev_tokens & neg_set)) or (
                    (fact_tokens & neg_set) and (ev_tokens & pos_set)
                ):
                    antonym_conflict = True
                    break

        combined_support = round(0.55 * best_ev.score + 0.45 * token_recall, 4)

        if numeric_conflict or neg_conflict or antonym_conflict:
            reasons = []
            if numeric_conflict:
                reasons.append(f"mâu thuẫn số liệu ({sorted(fact_nums)} vs {sorted(ev_nums)})")
            if neg_conflict:
                reasons.append("mâu thuẫn phủ định")
            if antonym_conflict:
                reasons.append("chứa cặp từ trái nghĩa với bằng chứng")
            return ClaimResult(
                claim_id=claim_id,
                claim_text=fact,
                verdict=Verdict.CONTRADICTED,
                hallucination_score=0.90,
                support_score=0.10,
                confidence=0.82,
                evidence=evidence,
                reasoning=f"Phát hiện {', '.join(reasons)} khi đối chiếu với bằng chứng hàng đầu.",
                method_details={"token_recall": round(token_recall, 4), "retrieval_score": best_ev.score},
            )

        if combined_support >= support_thresh and token_recall >= 0.45:
            return ClaimResult(
                claim_id=claim_id,
                claim_text=fact,
                verdict=Verdict.SUPPORTED,
                hallucination_score=round(1.0 - combined_support, 4),
                support_score=combined_support,
                confidence=round(min(0.95, 0.5 + combined_support * 0.45), 4),
                evidence=evidence,
                reasoning=(
                    f"Fact khớp cao với bằng chứng truy xuất (token recall={token_recall:.2f}, "
                    f"retrieval={best_ev.score:.2f})."
                ),
                method_details={"token_recall": round(token_recall, 4), "retrieval_score": best_ev.score},
            )

        if token_recall < 0.22 and best_ev.score < 0.30:
            return ClaimResult(
                claim_id=claim_id,
                claim_text=fact,
                verdict=Verdict.NOT_SUPPORTED,
                hallucination_score=round(1.0 - combined_support, 4),
                support_score=combined_support,
                confidence=0.72,
                evidence=evidence,
                reasoning=(
                    f"Không tìm thấy bằng chứng đủ liên quan trong ngữ cảnh "
                    f"(token recall={token_recall:.2f}, retrieval={best_ev.score:.2f})."
                ),
                method_details={"token_recall": round(token_recall, 4), "retrieval_score": best_ev.score},
            )

        return ClaimResult(
            claim_id=claim_id,
            claim_text=fact,
            verdict=Verdict.UNCERTAIN,
            hallucination_score=round(1.0 - combined_support, 4),
            support_score=combined_support,
            confidence=0.50,
            evidence=evidence,
            reasoning=(
                f"Có liên quan một phần tới ngữ cảnh nhưng chưa đủ bằng chứng khẳng định hay phủ định "
                f"(token recall={token_recall:.2f}, support={combined_support:.2f})."
            ),
            method_details={"token_recall": round(token_recall, 4), "retrieval_score": best_ev.score},
        )

    def _verify_with_nli(
        self,
        claim_id: int,
        fact: str,
        evidence: List[EvidenceItem],
    ) -> ClaimResult:
        if not evidence:
            return ClaimResult(
                claim_id=claim_id,
                claim_text=fact,
                verdict=Verdict.NOT_SUPPORTED,
                hallucination_score=0.85,
                support_score=0.15,
                confidence=0.75,
                evidence=[],
                reasoning="Không có bằng chứng truy xuất để chạy NLI.",
            )

        rec = self.model_manager.get_record("nli")
        model = rec.instance
        tokenizer = rec.tokenizer

        best_entail, best_contra, best_neutral = 0.0, 0.0, 1.0
        for ev in evidence:
            probs = _run_nli_pair(model, tokenizer, premise=ev.text, hypothesis=fact, device=rec.device)
            if probs["entailment"] > best_entail:
                best_entail = probs["entailment"]
                best_neutral = probs["neutral"]
            if probs["contradiction"] > best_contra:
                best_contra = probs["contradiction"]

        if best_contra >= 0.55 and best_contra > best_entail:
            verdict = Verdict.CONTRADICTED
            h_score = round(best_contra, 4)
            s_score = round(1.0 - best_contra, 4)
            conf = best_contra
            reason = f"NLI xác định mâu thuẫn với bằng chứng (contradiction={best_contra:.2f})."
        elif best_entail >= 0.55:
            verdict = Verdict.SUPPORTED
            h_score = round(1.0 - best_entail, 4)
            s_score = round(best_entail, 4)
            conf = best_entail
            reason = f"NLI xác định bằng chứng hỗ trợ fact (entailment={best_entail:.2f})."
        elif best_neutral >= 0.55:
            verdict = Verdict.NOT_SUPPORTED
            h_score = round(1.0 - best_entail, 4)
            s_score = round(best_entail, 4)
            conf = best_neutral
            reason = f"NLI xác định không đủ bằng chứng hỗ trợ (neutral={best_neutral:.2f})."
        else:
            verdict = Verdict.UNCERTAIN
            h_score = round(0.5 * (1.0 - best_entail + best_contra), 4)
            s_score = round(1.0 - h_score, 4)
            conf = max(best_entail, best_contra, best_neutral)
            reason = "Xác suất NLI phân tán, chưa đủ cơ sở kết luận."

        return ClaimResult(
            claim_id=claim_id,
            claim_text=fact,
            verdict=verdict,
            hallucination_score=h_score,
            support_score=s_score,
            confidence=round(conf, 4),
            evidence=evidence,
            reasoning=reason,
            method_details={
                "entailment": round(best_entail, 4),
                "contradiction": round(best_contra, 4),
                "neutral": round(best_neutral, 4),
            },
        )


def _run_nli_pair(
    model: Any,
    tokenizer: Any,
    premise: str,
    hypothesis: str,
    device: str,
) -> Dict[str, float]:
    """Shared NLI inference helper resolving id2label indices dynamically."""
    inputs = tokenizer(
        premise,
        hypothesis,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits[0], dim=-1).detach().cpu().tolist()

    id2label = getattr(model.config, "id2label", {0: "entailment", 1: "neutral", 2: "contradiction"})
    mapped = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
    for idx, prob in enumerate(probs):
        lbl = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
        if "entail" in lbl:
            mapped["entailment"] = float(prob)
        elif "contra" in lbl:
            mapped["contradiction"] = float(prob)
        elif "neutral" in lbl:
            mapped["neutral"] = float(prob)
    return mapped
