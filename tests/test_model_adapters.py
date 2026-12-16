"""Unit tests for HHEM-2.1, NLI, LLM-as-a-Judge, and OpenAI-compatible provider."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from config.config import AppConfig
from src.detection.hhem_detector import HHEMDetector
from src.detection.llm_judge import LLMJudgeDetector
from src.detection.nli_detector import NLIDetector
from src.models.llm_providers import BaseLLMProvider, OpenAICompatibleProvider
from src.models.model_manager import ModelManager
from src.schemas import DetectionRequest, MethodStatus, Verdict


def test_model_dependent_detectors_report_not_ready_when_unloaded() -> None:
    cfg = AppConfig.load()
    cfg.set("detection.llm_judge.provider", "none")
    mgr = ModelManager(cfg)
    req = DetectionRequest(
        question="Q?",
        context="Earth orbits the Sun.",
        answer="Earth orbits the Sun.",
    )

    hhem_res = HHEMDetector(cfg, mgr).detect(req)
    nli_res = NLIDetector(cfg, mgr).detect(req)
    judge_res = LLMJudgeDetector(cfg, mgr).detect(req)

    for res in (hhem_res, nli_res, judge_res):
        assert res.status == MethodStatus.NOT_READY
        assert res.hallucination_score is None
        assert res.support_score is None


def test_hhem_detector_with_mocked_model() -> None:
    cfg = AppConfig.load()
    mgr = ModelManager(cfg)

    mock_hhem = MagicMock()
    mock_hhem.predict.return_value = [0.12]
    mgr.register_external_model("hhem", instance=mock_hhem, tokenizer=MagicMock(), device="cpu")

    detector = HHEMDetector(cfg, mgr)
    req = DetectionRequest(
        question="Who wrote Hamlet?",
        context="Hamlet was written by William Shakespeare.",
        answer="Hamlet was written by Charles Dickens.",
    )
    res = detector.detect(req)
    assert res.status == MethodStatus.COMPLETED
    assert res.hallucination_score == 0.88
    assert res.verdict == Verdict.CONTRADICTED


def test_nli_detector_with_mocked_deberta_model() -> None:
    cfg = AppConfig.load()
    mgr = ModelManager(cfg)

    class _FakeTokenizer:
        def __call__(self, premise, hypothesis, **kwargs):
            return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    class _FakeNLIModel:
        config = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})

        def __call__(self, **kwargs):
            # High entailment logits
            return SimpleNamespace(logits=torch.tensor([[4.0, 0.2, -2.0]]))

    mgr.register_external_model("nli", instance=_FakeNLIModel(), tokenizer=_FakeTokenizer(), device="cpu")
    detector = NLIDetector(cfg, mgr)
    req = DetectionRequest(
        question="What is the boiling point of water?",
        context="Water boils at 100 degrees Celsius at sea level.",
        answer="Water boils at 100 degrees Celsius at sea level.",
    )
    res = detector.detect(req)
    assert res.status == MethodStatus.COMPLETED
    assert res.verdict == Verdict.SUPPORTED
    assert res.support_score is not None and res.support_score > 0.9


def test_llm_judge_parses_json_and_handles_bad_json() -> None:
    cfg = AppConfig.load()
    mgr = ModelManager(cfg)

    class _JsonProvider(BaseLLMProvider):
        provider_name = "mock_qwen"

        def __init__(self, output: str) -> None:
            self.output = output

        def is_available(self) -> tuple[bool, str]:
            return True, "ready"

        def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.1, max_tokens: int = 1024) -> str:
            return self.output

    good_json = json.dumps(
        {
            "overall_verdict": "Contradicted",
            "overall_hallucination_score": 0.92,
            "reasoning": "Answer contradicts context date.",
            "claims": [
                {
                    "claim": "Python was released in 2010.",
                    "verdict": "Contradicted",
                    "hallucination_score": 0.92,
                    "confidence": 0.95,
                    "evidence": "Python was first released in 1991.",
                    "reasoning": "1991 vs 2010.",
                }
            ],
        }
    )
    judge_ok = LLMJudgeDetector(cfg, mgr, llm_provider=_JsonProvider(f"```json\n{good_json}\n```"))
    req = DetectionRequest(
        question="When was Python released?",
        context="Python was first released in 1991.",
        answer="Python was released in 2010.",
    )
    res_ok = judge_ok.detect(req)
    assert res_ok.status == MethodStatus.COMPLETED
    assert res_ok.verdict == Verdict.CONTRADICTED
    assert res_ok.hallucination_score == 0.92
    assert len(res_ok.claims) == 1

    judge_bad = LLMJudgeDetector(cfg, mgr, llm_provider=_JsonProvider("Not valid JSON at all"))
    res_bad = judge_bad.detect(req)
    assert res_bad.status == MethodStatus.ERROR
    assert res_bad.hallucination_score is None


def test_openai_compatible_provider_http_mock() -> None:
    provider = OpenAICompatibleProvider(
        api_base="http://localhost:8000/v1",
        model_name="Qwen/Qwen2.5-7B-Instruct",
        api_key="test-key",
    )
    ready, _ = provider.is_available()
    assert ready is True

    fake_resp = MagicMock()
    fake_resp.json.return_value = {"choices": [{"message": {"content": "hello judge"}}]}
    fake_resp.raise_for_status.return_value = None

    with patch("src.models.llm_providers.requests.post", return_value=fake_resp) as post_mock:
        out = provider.generate("test prompt")
        assert out == "hello judge"
        post_mock.assert_called_once()

def test_llm_judge_loads_prompt_from_configured_file(tmp_path) -> None:
    cfg = AppConfig.load()
    mgr = ModelManager(cfg)
    prompt_file = tmp_path / "judge_prompt_v5_3.txt"
    expected_prompt = "Test judge system prompt with strict context grounding."
    prompt_file.write_text(expected_prompt, encoding="utf-8")
    cfg.set("detection.llm_judge.system_prompt_path", str(prompt_file))

    class _CaptureProvider(BaseLLMProvider):
        provider_name = "capture_provider"

        def __init__(self) -> None:
            self.system_prompt = ""

        def is_available(self) -> tuple[bool, str]:
            return True, "ready"

        def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.1, max_tokens: int = 1024) -> str:
            self.system_prompt = system_prompt
            return json.dumps({"overall_verdict": "Supported", "overall_hallucination_score": 0.0})

    provider = _CaptureProvider()
    detector = LLMJudgeDetector(cfg, mgr, llm_provider=provider)
    result = detector.detect(
        DetectionRequest("Q?", "Context supports the answer.", "The answer is supported.")
    )
    assert result.status == MethodStatus.COMPLETED
    assert provider.system_prompt == expected_prompt
    assert result.metadata["prompt_source"] == str(prompt_file)

def test_model_manager_downloads_pretrained_snapshot_to_configured_path(tmp_path) -> None:
    cfg = AppConfig.load()
    mgr = ModelManager(cfg)
    rec = mgr.get_record("nli")
    rec.local_path = tmp_path / "deberta_nli"

    with patch("huggingface_hub.snapshot_download", return_value=str(rec.local_path)) as download:
        source = mgr._resolve_model_source(rec, local_files_only=False)

    assert source == str(rec.local_path)
    download.assert_called_once_with(
        repo_id=rec.model_id,
        local_dir=str(rec.local_path),
        local_files_only=False,
    )


def test_model_manager_ignores_download_metadata_without_model_files(tmp_path) -> None:
    cfg = AppConfig.load()
    mgr = ModelManager(cfg)
    rec = mgr.get_record("nli")
    rec.local_path = tmp_path / "deberta_nli"
    metadata_dir = rec.local_path / ".cache" / "huggingface"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "metadata.json").write_text("{}", encoding="utf-8")
    assert rec.has_local_files() is False

    (rec.local_path / "config.json").write_text("{}", encoding="utf-8")
    assert rec.has_local_files() is False

    (rec.local_path / "model.safetensors").write_bytes(b"weights")
    assert rec.has_local_files() is True
