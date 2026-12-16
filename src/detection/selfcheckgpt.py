"""SelfCheckGPT detector: stochastic sampling and inter-response consistency verification."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config.config import AppConfig
from src.detection.base import BaseDetector, aggregate_claim_verdict
from src.detection.factscore import _content_tokens, _has_negation, _run_nli_pair
from src.models.llm_providers import BaseLLMProvider, create_llm_provider
from src.models.model_manager import ModelManager
from src.retrieval.claim_extractor import ClaimExtractor, split_sentences
from src.schemas import (
    ClaimResult,
    DetectionRequest,
    EvidenceItem,
    MethodResult,
    MethodStatus,
    ReadinessStatus,
    Verdict,
)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _jaccard_similarity(a: str, b: str) -> float:
    ta = set(_TOKEN_RE.findall((a or "").lower()))
    tb = set(_TOKEN_RE.findall((b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class SelfCheckGPTDetector(BaseDetector):
    """Implements SelfCheckGPT via multi-sample generation and cross-sample consistency scoring."""

    method_name = "selfcheckgpt"
    display_name = "SelfCheckGPT"
    requires_model = False  # Ready when reference_samples are supplied OR an LLM provider is active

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

    def _get_provider(self) -> BaseLLMProvider:
        if self._explicit_provider is not None:
            return self._explicit_provider
        return create_llm_provider(self.config, self.model_manager)

    def check_readiness(self) -> ReadinessStatus:
        provider = self._get_provider()
        provider_available, provider_reason = provider.is_available()
        similarity_backend = self._active_similarity_backend()
        require_neural = bool(
            self.config.get("detection.selfcheckgpt.require_neural_backend", True)
        )
        neural_available = similarity_backend in {"nli_consistency", "embedding_consistency"}
        if require_neural and not neural_available:
            return ReadinessStatus(
                method_name=self.method_name,
                is_ready=False,
                reason=(
                    "SelfCheckGPT cần mô hình NLI hoặc Embedding đã tải để so sánh ngữ nghĩa. "
                    "Không sử dụng lexical fallback khi chế độ neural bắt buộc đang bật."
                ),
                model_id=similarity_backend,
                device=self.model_manager.resolve_device(),
                details={
                    "provider_ready": provider_available,
                    "provider_name": provider.provider_name,
                    "similarity_backend": similarity_backend,
                },
            )

        return ReadinessStatus(
            method_name=self.method_name,
            is_ready=True,
            reason=(
                f"SelfCheckGPT dùng backend {similarity_backend}; "
                + (
                    f"LLM provider {provider.provider_name} sẵn sàng để tự sinh mẫu."
                    if provider_available
                    else "Có thể cung cấp sẵn reference_samples; tự sinh mẫu cần cấu hình LLM provider. " + provider_reason
                )
            ),
            model_id=provider.provider_name,
            device=self.model_manager.resolve_device(),
            details={
                "provider_ready": provider_available,
                "provider_name": provider.provider_name,
                "similarity_backend": similarity_backend,
                "is_fallback": similarity_backend == "lexical_fallback",
            },
        )

    def _run_detection(self, request: DetectionRequest) -> MethodResult:
        num_samples = int(
            request.metadata.get("selfcheck_num_samples")
            or self.config.get("detection.selfcheckgpt.num_samples", 5)
        )
        temperature = float(self.config.get("detection.selfcheckgpt.temperature", 0.7))
        threshold = float(self.config.get("detection.selfcheckgpt.inconsistency_threshold", 0.50))

        samples = [s.strip() for s in (request.reference_samples or []) if s and s.strip()]
        sample_source = "user_provided_samples"

        if not samples:
            provider = self._get_provider()
            available, reason = provider.is_available()
            if not available:
                return MethodResult(
                    method_name=self.method_name,
                    display_name=self.display_name,
                    status=MethodStatus.NOT_READY,
                    verdict=Verdict.UNCERTAIN,
                    hallucination_score=None,
                    support_score=None,
                    explanation=(
                        "SelfCheckGPT cần nhiều câu trả lời mẫu độc lập (reference_samples) hoặc "
                        f"một LLM provider đang hoạt động để tự sinh mẫu. {reason}"
                    ),
                    error_message=reason,
                    model_id=provider.provider_name,
                )

            prompt = self._build_sampling_prompt(request.question, request.context)
            samples = provider.generate_samples(
                prompt=prompt,
                num_samples=num_samples,
                temperature=temperature,
                max_tokens=512,
            )
            sample_source = f"generated:{provider.provider_name}"

        claims = self.claim_extractor.extract_claims(request.answer)
        if not claims:
            return MethodResult(
                method_name=self.method_name,
                display_name=self.display_name,
                status=MethodStatus.COMPLETED,
                verdict=Verdict.UNCERTAIN,
                hallucination_score=None,
                support_score=None,
                explanation="Không trích xuất được claim nào từ câu trả lời.",
            )

        sim_backend = self._active_similarity_backend()
        is_fallback = sim_backend == "lexical_fallback"
        unique_samples = len({s.lower() for s in samples})
        identical_warning = len(samples) > 1 and unique_samples == 1

        claim_results: List[ClaimResult] = []
        for idx, claim in enumerate(claims, start=1):
            inconsistency, best_matches = self._score_claim_consistency(claim, samples, sim_backend)
            consistency = round(1.0 - inconsistency, 4)

            if inconsistency >= 0.72:
                verdict = Verdict.CONTRADICTED
                reason = (
                    f"Thông tin bất nhất cao ({inconsistency:.2f}) so với {len(samples)} mẫu tham chiếu; "
                    "khả năng cao là nội dung tự bịa đặt."
                )
            elif inconsistency >= threshold:
                verdict = Verdict.NOT_SUPPORTED
                reason = (
                    f"Độ nhất quán thấp ({consistency:.2f}) across {len(samples)} mẫu; "
                    "không tìm thấy sự lặp lại ổn định trong các lần sinh mẫu."
                )
            elif inconsistency < max(0.0, threshold - 0.08):
                verdict = Verdict.SUPPORTED
                reason = f"Nhất quán cao ({consistency:.2f}) trên {len(samples)} mẫu độc lập."
            else:
                verdict = Verdict.UNCERTAIN
                reason = f"Độ nhất quán trung bình ({consistency:.2f}), chưa đủ rõ để kết luận."

            claim_results.append(
                ClaimResult(
                    claim_id=idx,
                    claim_text=claim,
                    verdict=verdict,
                    hallucination_score=round(inconsistency, 4),
                    support_score=consistency,
                    confidence=round(abs(consistency - 0.5) * 2.0 * 0.5 + 0.5, 4),
                    evidence=best_matches,
                    reasoning=reason,
                    method_details={
                        "num_samples": len(samples),
                        "sample_source": sample_source,
                        "similarity_backend": sim_backend,
                    },
                )
            )

        scores = [c.hallucination_score for c in claim_results if c.hallucination_score is not None]
        mean_inconsistency = round(sum(scores) / len(scores), 4) if scores else None
        mean_consistency = round(1.0 - mean_inconsistency, 4) if mean_inconsistency is not None else None
        overall_verdict = aggregate_claim_verdict(claim_results, hallucination_threshold=threshold)

        mode_note = " [chế độ lexical fallback gần đúng]" if is_fallback else f" [backend={sim_backend}]"
        dup_note = " (Cảnh báo: các mẫu sinh ra giống hệt nhau)" if identical_warning else ""

        return MethodResult(
            method_name=self.method_name,
            display_name=self.display_name,
            status=MethodStatus.COMPLETED,
            verdict=overall_verdict,
            hallucination_score=mean_inconsistency,
            support_score=mean_consistency,
            claims=claim_results,
            explanation=(
                f"SelfCheckGPT so sánh {len(claim_results)} claims trên {len(samples)} mẫu "
                f"({sample_source}){mode_note}{dup_note}. Điểm bất nhất trung bình = {mean_inconsistency:.2f}."
            ),
            evidence_summary=[
                EvidenceItem(text=s, source="sample_response", score=0.0, rank=i + 1)
                for i, s in enumerate(samples[:5])
            ],
            model_id=f"{sample_source}:{sim_backend}",
            metadata={
                "num_samples_used": len(samples),
                "unique_samples": unique_samples,
                "identical_samples_warning": identical_warning,
                "sample_source": sample_source,
                "similarity_backend": sim_backend,
                "is_fallback": is_fallback,
                "samples": samples,
            },
        )

    def _active_similarity_backend(self) -> str:
        requested = str(self.config.get("detection.selfcheckgpt.similarity_backend", "auto")).lower()
        require_neural = bool(
            self.config.get("detection.selfcheckgpt.require_neural_backend", True)
        )
        if requested == "auto":
            if self.model_manager.is_loaded("nli"):
                return "nli_consistency"
            if self.model_manager.is_loaded("embedding"):
                return "embedding_consistency"
            return "neural_unavailable" if require_neural else "lexical_fallback"
        if requested == "nli":
            if self.model_manager.is_loaded("nli"):
                return "nli_consistency"
            return "neural_unavailable" if require_neural else "lexical_fallback"
        if requested == "embedding":
            if self.model_manager.is_loaded("embedding"):
                return "embedding_consistency"
            return "neural_unavailable" if require_neural else "lexical_fallback"
        if requested in {"tfidf", "lexical", "lexical_fallback"}:
            return "neural_unavailable" if require_neural else "lexical_fallback"
        return "neural_unavailable" if require_neural else "lexical_fallback"

    def _score_claim_consistency(
        self,
        claim: str,
        samples: List[str],
        sim_backend: str,
    ) -> Tuple[float, List[EvidenceItem]]:
        """Compute claim inconsistency = 1 - mean_sample(max_sentence_similarity)."""
        nli_rec = self.model_manager.get_record("nli") if sim_backend == "nli_consistency" else None
        emb_rec = self.model_manager.get_record("embedding")
        emb_model = emb_rec.instance if self.model_manager.is_loaded("embedding") else None

        sample_max_sims: List[float] = []
        matched_evidence: List[EvidenceItem] = []

        for s_idx, sample in enumerate(samples, start=1):
            sample_sents = split_sentences(sample) or [sample]
            best_sim = 0.0
            best_sent = sample_sents[0]

            if sim_backend == "nli_consistency" and nli_rec is not None and nli_rec.instance is not None:
                best_entail = -1.0
                for sent in sample_sents:
                    probs = _run_nli_pair(
                        nli_rec.instance,
                        nli_rec.tokenizer,
                        premise=sent,
                        hypothesis=claim,
                        device=nli_rec.device,
                    )
                    # Support proxy: entailment vs contradiction
                    support_val = max(0.0, min(1.0, probs["entailment"] * (1.0 - probs["contradiction"])))
                    if support_val > best_entail:
                        best_entail = support_val
                        best_sim = support_val
                        best_sent = sent
            elif emb_model is not None:
                try:
                    c_emb = emb_model.encode([claim], normalize_embeddings=True)
                    s_emb = emb_model.encode(sample_sents, normalize_embeddings=True)
                    sims = np.matmul(np.asarray(c_emb), np.asarray(s_emb).T).flatten()
                    sims = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
                    best_idx = int(np.argmax(sims))
                    best_sim = float(sims[best_idx])
                    best_sent = sample_sents[best_idx]
                except Exception:
                    best_sim, best_sent = self._lexical_best_match(claim, sample_sents)
            else:
                best_sim, best_sent = self._lexical_best_match(claim, sample_sents)

            sample_max_sims.append(best_sim)
            matched_evidence.append(
                EvidenceItem(
                    text=best_sent,
                    source=f"sample_{s_idx}",
                    score=round(best_sim, 4),
                    rank=s_idx,
                )
            )

        mean_consistency = float(sum(sample_max_sims) / max(len(sample_max_sims), 1))
        inconsistency = float(np.clip(1.0 - mean_consistency, 0.0, 1.0))
        matched_evidence.sort(key=lambda item: item.score, reverse=True)
        return inconsistency, matched_evidence[:3]

    @staticmethod
    def _lexical_best_match(claim: str, sentences: List[str]) -> Tuple[float, str]:
        try:
            vec = TfidfVectorizer(ngram_range=(1, 1), lowercase=True)
            mat = vec.fit_transform([claim, *sentences])
            tfidf_sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
        except ValueError:
            tfidf_sims = np.zeros(len(sentences), dtype=float)

        claim_tokens = _content_tokens(claim)
        claim_neg = _has_negation(claim)
        best_score = -1.0
        best_sent = sentences[0]
        for idx, sent in enumerate(sentences):
            sent_tokens = _content_tokens(sent)
            content_recall = (
                len(claim_tokens & sent_tokens) / max(len(claim_tokens), 1)
                if claim_tokens
                else _jaccard_similarity(claim, sent)
            )
            jacc = _jaccard_similarity(claim, sent)
            score = 0.45 * float(tfidf_sims[idx]) + 0.35 * content_recall + 0.20 * jacc
            if claim_neg != _has_negation(sent):
                score *= 0.35
            if score > best_score:
                best_score = score
                best_sent = sent
        return max(0.0, min(1.0, best_score)), best_sent

    @staticmethod
    def _build_sampling_prompt(question: str, context: str) -> str:
        if context.strip():
            return f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer concisely and factually:"
        return f"Question:\n{question}\n\nAnswer concisely and factually:"
