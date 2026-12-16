"""LLM-as-a-Judge detector powered by Qwen2.5-7B-Instruct or configurable API provider."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.config import AppConfig
from src.detection.base import BaseDetector, aggregate_claim_verdict
from src.models.llm_providers import BaseLLMProvider, create_llm_provider
from src.models.model_manager import ModelManager
from src.schemas import (
    ClaimResult,
    DetectionRequest,
    EvidenceItem,
    MethodResult,
    MethodStatus,
    ReadinessStatus,
    Verdict,
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = """You are a rigorous AI Hallucination Judge.
Your task is to verify an LLM answer strictly against the provided Context (do NOT rely on outside parametric knowledge when evaluating whether claims are supported by the Context).
Decompose the answer into factual claims and classify each claim strictly into one of four labels:
- "Supported": explicitly supported by the context.
- "Contradicted": directly contradicted by the context.
- "Not Supported": no supporting evidence is found in the context (do NOT confuse missing evidence with contradiction).
- "Uncertain": ambiguous or insufficient information to determine.

Return ONLY valid JSON matching this schema:
{
  "overall_verdict": "Supported | Contradicted | Not Supported | Uncertain",
  "overall_hallucination_score": 0.0,
  "reasoning": "Concise overall explanation grounded in the context",
  "claims": [
    {
      "claim": "Atomic factual claim text",
      "verdict": "Supported | Contradicted | Not Supported | Uncertain",
      "hallucination_score": 0.0,
      "confidence": 0.9,
      "evidence": "Exact quote or paraphrase from context, or empty string if none",
      "reasoning": "Why this verdict was assigned"
    }
  ]
}"""


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("LLM Judge trả về phản hồi rỗng.")

    match = _JSON_BLOCK_RE.search(text)
    candidate = match.group(1) if match else text
    if not candidate.startswith("{"):
        first = candidate.find("{")
        last = candidate.rfind("}")
        if first != -1 and last != -1 and last > first:
            candidate = candidate[first : last + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError("Phản hồi JSON của LLM Judge không phải object.")
    if "overall_verdict" not in parsed:
        raise ValueError("JSON của LLM Judge thiếu trường bắt buộc 'overall_verdict'.")
    if "overall_hallucination_score" in parsed and parsed["overall_hallucination_score"] is not None:
        score = float(parsed["overall_hallucination_score"])
        if score < 0.0 or score > 1.0:
            raise ValueError("overall_hallucination_score phải nằm trong đoạn [0.0, 1.0].")
    return parsed


class LLMJudgeDetector(BaseDetector):
    """LLM-as-a-Judge evaluator supporting Qwen2.5-7B-Instruct (local/Kaggle) and API providers."""

    method_name = "llm_judge"
    display_name = "LLM-as-a-Judge (Qwen2.5-7B)"
    requires_model = True

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        model_manager: Optional[ModelManager] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
    ) -> None:
        self.config = config or AppConfig.load()
        self.model_manager = model_manager or ModelManager(self.config)
        self._explicit_provider = llm_provider

    def _load_system_prompt(self) -> tuple[str, str]:
        """Load the configured Stage 2 prompt, or use the bundled baseline prompt."""
        configured_path = str(
            self.config.get("detection.llm_judge.system_prompt_path", "") or ""
        ).strip()
        if not configured_path:
            return _SYSTEM_PROMPT, "bundled_baseline"

        prompt_path = self.config.resolve_path(configured_path)
        if not prompt_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy prompt LLM Judge được cấu hình: {prompt_path}"
            )
        prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError(f"Prompt LLM Judge đang rỗng: {prompt_path}")
        return prompt, str(prompt_path)

    def _get_provider(self) -> BaseLLMProvider:
        if self._explicit_provider is not None:
            return self._explicit_provider
        return create_llm_provider(self.config, self.model_manager)

    def check_readiness(self) -> ReadinessStatus:
        provider = self._get_provider()
        available, reason = provider.is_available()
        try:
            _, prompt_source = self._load_system_prompt()
        except Exception as exc:
            return ReadinessStatus(
                method_name=self.method_name,
                is_ready=False,
                reason=str(exc),
                model_id=self.model_manager.get_record("qwen_judge").model_id,
                device=self.model_manager.resolve_device(),
                details={"provider": provider.provider_name, "prompt_error": str(exc)},
            )
        model_id = (
            self.model_manager.get_record("qwen_judge").model_id
            if provider.provider_name in {"local_hf", "none"}
            else str(self.config.get("detection.llm_judge.api_model", "Qwen/Qwen2.5-7B-Instruct"))
        )
        return ReadinessStatus(
            method_name=self.method_name,
            is_ready=available,
            reason=reason,
            model_id=model_id,
            device=self.model_manager.resolve_device(),
            details={"provider": provider.provider_name, "prompt_source": prompt_source},
        )

    def _run_detection(self, request: DetectionRequest) -> MethodResult:
        provider = self._get_provider()
        user_prompt = (
            f"Question:\n{request.question}\n\n"
            f"Context:\n{request.context or '(No context provided)'}\n\n"
            f"LLM Answer:\n{request.answer}\n\n"
            "Evaluate the LLM Answer and return the JSON verdict."
        )
        max_tokens = int(self.config.get("models.qwen_judge.max_new_tokens", 1024))
        temperature = float(self.config.get("models.qwen_judge.temperature", 0.1))
        system_prompt, prompt_source = self._load_system_prompt()

        raw_output = provider.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        payload = _extract_json_payload(raw_output)

        raw_claims = payload.get("claims") or []
        claims: List[ClaimResult] = []
        for idx, item in enumerate(raw_claims, start=1):
            if not isinstance(item, dict):
                continue
            c_verdict = Verdict.from_str(str(item.get("verdict", "Uncertain")))
            c_score = item.get("hallucination_score")
            h_score = float(max(0.0, min(1.0, float(c_score)))) if c_score is not None else None
            s_score = round(1.0 - h_score, 4) if h_score is not None else None
            conf_raw = item.get("confidence")
            conf = float(max(0.0, min(1.0, float(conf_raw)))) if conf_raw is not None else None
            ev_text = str(item.get("evidence") or "").strip()
            ev_list = [EvidenceItem(text=ev_text, source="llm_judge_citation", score=1.0, rank=1)] if ev_text else []

            claims.append(
                ClaimResult(
                    claim_id=idx,
                    claim_text=str(item.get("claim") or "").strip(),
                    verdict=c_verdict,
                    hallucination_score=round(h_score, 4) if h_score is not None else None,
                    support_score=s_score,
                    confidence=round(conf, 4) if conf is not None else None,
                    evidence=ev_list,
                    reasoning=str(item.get("reasoning") or "").strip(),
                )
            )

        raw_overall_score = payload.get("overall_hallucination_score")
        if raw_overall_score is not None:
            overall_h = round(max(0.0, min(1.0, float(raw_overall_score))), 4)
        else:
            valid_scores = [c.hallucination_score for c in claims if c.hallucination_score is not None]
            overall_h = round(sum(valid_scores) / len(valid_scores), 4) if valid_scores else None

        overall_s = round(1.0 - overall_h, 4) if overall_h is not None else None
        overall_verdict = Verdict.from_str(str(payload.get("overall_verdict", "")))
        if overall_verdict == Verdict.UNCERTAIN and claims:
            overall_verdict = aggregate_claim_verdict(claims)

        evidence_summary = [ev for c in claims for ev in c.evidence][:5]
        top_evidence = str(payload.get("evidence") or "").strip()
        if top_evidence and not evidence_summary:
            evidence_summary = [EvidenceItem(text=top_evidence, source="llm_judge_citation", score=1.0, rank=1)]

        default_reason = (
            f"LLM-as-a-Judge kết luận {overall_verdict.value} (answer-level)."
            if not claims
            else "Đã đánh giá bằng LLM-as-a-Judge."
        )
        return MethodResult(
            method_name=self.method_name,
            display_name=self.display_name,
            status=MethodStatus.COMPLETED,
            verdict=overall_verdict,
            hallucination_score=overall_h,
            support_score=overall_s,
            claims=claims,
            explanation=str(payload.get("reasoning") or default_reason).strip(),
            evidence_summary=evidence_summary,
            model_id=provider.provider_name,
            metadata={
                "raw_json": payload,
                "answer_level_only": len(claims) == 0,
                "prompt_source": prompt_source,
            },
        )
