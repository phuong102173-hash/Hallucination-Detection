"""Tests for SelfCheckGPT consistency detection and provider handling."""

from __future__ import annotations

from config.config import AppConfig
from src.detection.selfcheckgpt import SelfCheckGPTDetector
from src.models.llm_providers import BaseLLMProvider
from src.models.model_manager import ModelManager
from src.schemas import DetectionRequest, MethodStatus, Verdict


class _StubLLMProvider(BaseLLMProvider):
    provider_name = "stub_llm"

    def __init__(self, samples: list[str]) -> None:
        self._samples = samples

    def is_available(self) -> tuple[bool, str]:
        return True, "Stub LLM ready"

    def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.1, max_tokens: int = 512) -> str:
        return self._samples[0]

    def generate_samples(self, prompt: str, num_samples: int = 5, **kwargs) -> list[str]:
        return self._samples[:num_samples]


def test_selfcheckgpt_not_ready_without_samples_or_provider() -> None:
    cfg = AppConfig.load()
    cfg.set("detection.llm_judge.provider", "none")
    detector = SelfCheckGPTDetector(config=cfg, model_manager=ModelManager(cfg))

    req = DetectionRequest(
        question="Who invented the telephone?",
        context="Alexander Graham Bell invented the telephone in 1876.",
        answer="Alexander Graham Bell invented the telephone in 1876.",
    )
    res = detector.detect(req)
    assert res.status == MethodStatus.NOT_READY
    assert res.hallucination_score is None


def test_selfcheckgpt_detects_consistent_vs_inconsistent_claims() -> None:
    cfg = AppConfig.load()
    # This test exercises the optional lexical approximation, not production neural mode.
    cfg.set("detection.selfcheckgpt.require_neural_backend", False)
    detector = SelfCheckGPTDetector(config=cfg, model_manager=ModelManager(cfg))

    req_consistent = DetectionRequest(
        question="What is the capital of Japan?",
        context="",
        answer="Tokyo is the capital city of Japan.",
        reference_samples=[
            "The capital city of Japan is Tokyo.",
            "Tokyo serves as the capital of Japan.",
            "Japan's capital is Tokyo.",
        ],
    )
    res_ok = detector.detect(req_consistent)
    assert res_ok.status == MethodStatus.COMPLETED
    assert res_ok.verdict == Verdict.SUPPORTED
    assert res_ok.hallucination_score is not None and res_ok.hallucination_score < 0.5

    req_inconsistent = DetectionRequest(
        question="What is the capital of Japan?",
        context="",
        answer="Kyoto is the capital of Mars and has 99 oceans.",
        reference_samples=[
            "The capital city of Japan is Tokyo.",
            "Tokyo is the capital of Japan.",
            "Japan's capital is Tokyo.",
        ],
    )
    res_bad = detector.detect(req_inconsistent)
    assert res_bad.status == MethodStatus.COMPLETED
    assert res_bad.verdict in {Verdict.CONTRADICTED, Verdict.NOT_SUPPORTED}
    assert res_bad.hallucination_score is not None and res_bad.hallucination_score >= 0.5


def test_selfcheckgpt_uses_llm_provider_when_available() -> None:
    cfg = AppConfig.load()
    # Allow this isolated provider-generation test to use its explicitly non-neural similarity backend.
    cfg.set("detection.selfcheckgpt.require_neural_backend", False)
    provider = _StubLLMProvider(
        samples=[
            "Water freezes at 0 degrees Celsius.",
            "At standard pressure, water freezes at 0 degrees Celsius.",
        ]
    )
    detector = SelfCheckGPTDetector(config=cfg, model_manager=ModelManager(cfg), llm_provider=provider)
    req = DetectionRequest(
        question="At what temperature does water freeze?",
        context="",
        answer="Water freezes at 0 degrees Celsius.",
    )
    res = detector.detect(req)
    assert res.status == MethodStatus.COMPLETED
    assert res.metadata["num_samples_used"] == 2

def test_selfcheckgpt_does_not_use_lexical_fallback_when_neural_is_required() -> None:
    cfg = AppConfig.load()
    cfg.set("detection.llm_judge.provider", "none")
    detector = SelfCheckGPTDetector(config=cfg, model_manager=ModelManager(cfg))
    request = DetectionRequest(
        question="What is the capital of Japan?",
        context="",
        answer="Tokyo is the capital of Japan.",
        reference_samples=["Tokyo is Japan's capital."],
    )
    result = detector.detect(request)
    assert result.status == MethodStatus.NOT_READY
    assert result.hallucination_score is None
    assert "lexical fallback" in result.explanation.lower()
