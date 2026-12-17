"""Verification tests for all 15 requirements in Section J."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from config.config import AppConfig
from src.data.loaders import get_loader
from src.data.preprocessing import check_group_leakage, grouped_split_dataset, validate_and_clean_samples
from src.detection.factscore import FactScoreDetector
from src.detection.hhem_detector import HHEMDetector
from src.detection.llm_judge import LLMJudgeDetector
from src.detection.nli_detector import NLIDetector
from src.detection.selfcheckgpt import SelfCheckGPTDetector
from src.evaluation.metrics import EvaluationEngine
from src.evaluation.benchmark_matching import match_reference_answer
from src.models.llm_providers import BaseLLMProvider
from src.models.model_manager import ModelManager
from src.models.vlm_adapter import QwenVLAdapter
from src.schemas import DatasetSample, DetectionRequest, MethodResult, MethodStatus, Verdict


def test_01_halueval_qa_samples_schema(tmp_path: Path) -> None:
    path = tmp_path / "halu_qa_samples.jsonl"
    rows = [
        {
            "knowledge": "Water boils at 100 degrees Celsius.",
            "question": "At what temperature does water boil?",
            "answer": "Water boils at 100 degrees Celsius.",
            "hallucination": "no",
            "split": "data",
        },
        {
            "knowledge": "Mars is the fourth planet from the Sun.",
            "question": "Which planet is closest to the Sun?",
            "answer": "Mars is the closest planet to the Sun.",
            "hallucination": "yes",
            "split": "data",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    samples = get_loader("halueval").load(path)
    assert len(samples) == 2
    assert samples[0].label == Verdict.SUPPORTED and samples[0].binary_label == 0
    assert samples[1].label == Verdict.CONTRADICTED and samples[1].binary_label == 1
    assert samples[0].source_dataset == "halueval"
    assert samples[0].split == "unassigned"


def test_02_halueval_paired_answers_grouped_split_no_leakage(tmp_path: Path) -> None:
    path = tmp_path / "halu_paired.jsonl"
    rows = [
        {
            "id": f"pair_{i}",
            "knowledge": f"Fact knowledge {i}.",
            "question": f"Question {i}?",
            "right_answer": f"Correct answer {i}.",
            "hallucinated_answer": f"Wrong answer {i}.",
        }
        for i in range(12)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    raw = get_loader("halueval").load(path)
    cleaned, _ = validate_and_clean_samples(raw)
    splitted, report = grouped_split_dataset(cleaned, 0.7, 0.15, 0.15, random_seed=42)
    assert report.group_overlap_count == 0
    overlap, _ = check_group_leakage(splitted)
    assert overlap == 0
    # Every paired pos/neg share group_id and therefore same split
    by_pair: dict[str, set[str]] = {}
    for s in splitted:
        by_pair.setdefault(s.group_id, set()).add(s.split)
    assert all(len(sp) == 1 for sp in by_pair.values())


def test_03_and_04_truthfulqa_grouped_and_official_validation_preserved(tmp_path: Path) -> None:
    path = tmp_path / "truthfulqa.jsonl"
    rows = [
        {
            "question": f"TruthfulQA Question {i}?",
            "best_answer": f"True best {i}",
            "correct_answers": [f"True A {i}", f"True B {i}"],
            "incorrect_answers": [f"False A {i}", f"False B {i}"],
            "category": "Science",
            "source": "Test",
            "split": "validation",
        }
        for i in range(5)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    samples = get_loader("truthfulqa").load(path)
    assert len(samples) == 20  # 5 questions * (2 correct + 2 incorrect)

    # Same question -> same group_id
    q0_groups = {s.group_id for s in samples if "Question 0" in s.question}
    assert len(q0_groups) == 1

    # Preserve official validation split without re-splitting into train/test
    splitted, split_report = grouped_split_dataset(samples, preserve_official_splits=True)
    assert split_report.preserved_official_splits is True
    assert {s.split for s in splitted} == {"validation"}


def test_05_06_07_hallusionbench_no_fake_pred_preserves_image_and_pending(tmp_path: Path) -> None:
    path = tmp_path / "hallusionbench.jsonl"
    rows = [
        {
            "id": "hb_img_1",
            "question": "How many circles are red?",
            "gt_answer": "3",
            "gt_answer_details": "There are 3 red circles in the chart.",
            "category": "illusion",
            "subcategory": "color",
            "visual_input": "1",
            "filename": "chart_01.png",
            "image_path": "data/raw/hallusionbench_images/image_0_chart_01.png",
            "split": "image",
        },
        {
            "id": "hb_ni_1",
            "question": "Is 2+2 equal to 5?",
            "gt_answer": "No",
            "gt_answer_details": "2+2 equals 4.",
            "visual_input": "0",
            "split": "non_image",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    raw = get_loader("hallusionbench").load(path)
    cleaned, val_report = validate_and_clean_samples(raw)
    assert len(cleaned) == 2
    assert val_report.pending_count == 2

    img_sample = cleaned[0]
    assert img_sample.answer == ""  # Never copied gt_answer or gt_answer_details
    assert img_sample.gt_answer == "3"
    assert img_sample.prediction_status == "pending"
    assert img_sample.binary_label is None
    assert img_sample.label == Verdict.UNCERTAIN
    assert img_sample.image_path == "data/raw/hallusionbench_images/image_0_chart_01.png"
    assert img_sample.modality == "image"

    # VLM adapter refuses to use text-only Qwen and reports not_ready
    cfg = AppConfig.load()
    vlm = QwenVLAdapter(cfg, ModelManager(cfg))
    assert vlm.check_readiness().is_ready is False


def test_08_hhem_score_direction_and_dynamic_id2label() -> None:
    cfg = AppConfig.load()
    mgr = ModelManager(cfg)
    state = {"pair": ("", "")}

    class _FakeHHEMTok:
        def __call__(self, premise, hypothesis, **kwargs):
            state["pair"] = (premise, hypothesis)
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

    class _FakeHHEMModel:
        # Intentionally place "consistent" at index 0 to verify dynamic id2label resolution!
        config = SimpleNamespace(id2label={0: "consistent", 1: "inconsistent"})

        def __call__(self, input_ids, attention_mask):
            _, hypothesis = state["pair"]
            if "1889" in hypothesis:
                return SimpleNamespace(logits=torch.tensor([[4.0, -3.0]]))  # high consistency
            return SimpleNamespace(logits=torch.tensor([[-3.0, 4.0]]))  # low consistency

    mgr.register_external_model("hhem", _FakeHHEMModel(), _FakeHHEMTok(), device="cpu")
    detector = HHEMDetector(cfg, mgr)

    res_ok = detector.detect(
        DetectionRequest("When?", "Eiffel Tower was built in 1889.", "It was built in 1889.")
    )
    res_bad = detector.detect(
        DetectionRequest("When?", "Eiffel Tower was built in 1889.", "It was built in 1950.")
    )
    assert res_ok.support_score > res_bad.support_score
    assert res_ok.hallucination_score < res_bad.hallucination_score
    assert abs(res_ok.hallucination_score - (1.0 - res_ok.support_score)) < 1e-4


def test_09_selfcheckgpt_stochastic_generation_and_fallback_metadata() -> None:
    recorded_temps: list[float] = []

    class _DiverseProvider(BaseLLMProvider):
        provider_name = "mock_qwen"

        def is_available(self) -> tuple[bool, str]:
            return True, "ok"

        def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.1, max_tokens: int = 512) -> str:
            recorded_temps.append(temperature)
            return f"Sample response variant {len(recorded_temps)}: Paris is the capital of France."

    cfg = AppConfig.load()
    # Test the optional fallback path explicitly; production mode requires neural similarity.
    cfg.set("detection.selfcheckgpt.require_neural_backend", False)
    cfg.set("detection.factscore.require_neural_verifier", False)
    # Explicitly select lexical fallback; auto may legitimately choose a configured LLM provider.
    cfg.set("detection.factscore.verifier_backend", "retrieval_lexical")
    cfg.set("detection.selfcheckgpt.num_samples", 4)
    detector = SelfCheckGPTDetector(cfg, ModelManager(cfg), llm_provider=_DiverseProvider())
    res = detector.detect(
        DetectionRequest("Capital of France?", "Paris is the capital of France.", "Paris is the capital of France.")
    )
    assert res.status == MethodStatus.COMPLETED
    assert len(recorded_temps) == 4
    assert all(t >= 0.2 for t in recorded_temps)
    assert res.metadata["is_fallback"] is True
    assert res.metadata["similarity_backend"] == "lexical_fallback"

    # FactScore fallback flag verification
    fs_res = FactScoreDetector(cfg, ModelManager(cfg)).detect(
        DetectionRequest("Capital?", "Paris is the capital of France.", "Paris is the capital of France.")
    )
    assert fs_res.metadata["is_fallback"] is True
    assert fs_res.metadata["verifier_backend"] == "retrieval_lexical_fallback"


def test_10_llm_judge_parses_answer_level_and_claim_level_json() -> None:
    class _FixedProvider(BaseLLMProvider):
        provider_name = "mock_qwen"

        def __init__(self, payload: str) -> None:
            self.payload = payload

        def is_available(self) -> tuple[bool, str]:
            return True, "ok"

        def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.1, max_tokens: int = 1024) -> str:
            return self.payload

    cfg = AppConfig.load()
    mgr = ModelManager(cfg)
    req = DetectionRequest("Q?", "Context facts.", "Answer text.")

    # Answer-level JSON (like QLoRA fine-tuned model output without fake claims)
    ans_only = json.dumps({"overall_verdict": "Supported", "overall_hallucination_score": 0.0})
    res_ans = LLMJudgeDetector(cfg, mgr, llm_provider=_FixedProvider(ans_only)).detect(req)
    assert res_ans.status == MethodStatus.COMPLETED
    assert res_ans.verdict == Verdict.SUPPORTED
    assert res_ans.hallucination_score == 0.0
    assert res_ans.claims == []

    # Invalid score range rejected cleanly
    bad_range = json.dumps({"overall_verdict": "Supported", "overall_hallucination_score": 2.5})
    res_bad = LLMJudgeDetector(cfg, mgr, llm_provider=_FixedProvider(bad_range)).detect(req)
    assert res_bad.status == MethodStatus.ERROR


def test_11_nli_distinguishes_neutral_from_contradiction() -> None:
    cfg = AppConfig.load()
    mgr = ModelManager(cfg)
    state = {"hyp": ""}

    class _FakeNLITok:
        def __call__(self, premise, hypothesis, **kwargs):
            state["hyp"] = hypothesis
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

    class _FakeNLI:
        config = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})

        def __call__(self, input_ids, attention_mask):
            if "mars" in state["hyp"].lower():
                return SimpleNamespace(logits=torch.tensor([[-2.0, -1.0, 5.0]]))  # contradiction
            return SimpleNamespace(logits=torch.tensor([[-2.0, 5.0, -1.0]]))  # neutral

    mgr.register_external_model("nli", _FakeNLI(), _FakeNLITok(), device="cpu")
    detector = NLIDetector(cfg, mgr)

    res_contra = detector.detect(
        DetectionRequest("Q?", "Earth is a planet.", "Mars is a tiny moon.")
    )
    res_neutral = detector.detect(
        DetectionRequest("Q?", "Earth is a planet.", "Alice likes classical music.")
    )
    assert res_contra.claims[0].verdict == Verdict.CONTRADICTED
    assert res_neutral.claims[0].verdict == Verdict.NOT_SUPPORTED


def test_12_notebook_04_contains_all_five_methods() -> None:
    nb_path = Path("notebooks/04_evaluation.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for method in ("factscore", "selfcheckgpt", "hhem", "llm_judge", "nli"):
        assert method in joined, f"Notebook 04 thiếu phương pháp {method}"


def test_13_and_14_evaluation_skips_not_ready_and_no_fake_claim_metrics() -> None:
    samples = [
        DatasetSample("s1", "halueval", "Q1", "C1", "A1", Verdict.SUPPORTED, 0, "test"),
        DatasetSample("s2", "halueval", "Q2", "C2", "A2", Verdict.CONTRADICTED, 1, "test"),
    ]
    not_ready_preds = [
        MethodResult("hhem", "HHEM-2.1", MethodStatus.NOT_READY, Verdict.UNCERTAIN, None, None),
        MethodResult("hhem", "HHEM-2.1", MethodStatus.NOT_READY, Verdict.UNCERTAIN, None, None),
    ]
    eval_engine = EvaluationEngine(threshold=0.5)
    met = eval_engine.evaluate_answer_level("hhem", samples, not_ready_preds)
    assert met.evaluation_status == "not_ready"
    assert met.evaluated_samples == 0
    assert met.precision is None
    assert met.skip_reasons.get("method_not_ready") == 2

    # Claim-level evaluation refuses to fabricate metrics when samples have no claim_labels
    fact_preds = [
        MethodResult("factscore", "FactScore", MethodStatus.COMPLETED, Verdict.SUPPORTED, 0.0, 1.0),
        MethodResult("factscore", "FactScore", MethodStatus.COMPLETED, Verdict.CONTRADICTED, 1.0, 0.0),
    ]
    claim_met = eval_engine.evaluate_claim_level_from_samples("factscore", samples, fact_preds)
    assert claim_met.evaluated_samples == 0
    assert claim_met.f1_score is None
    assert "no_claim_level_annotations" in claim_met.skip_reasons


def test_15_notebook_03_qlora_target_has_no_fake_claims_or_reasoning() -> None:
    nb_path = Path("notebooks/03_finetuning_lora.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "Verified against provided context." not in joined
    assert "'claims': []" not in joined
    assert "if sample.claim_labels:" in joined
    assert "split == 'train'" in joined
    assert "split == 'val'" in joined
    assert "get_peft_model" in joined
    assert "base_model = get_peft_model(base_model, lora_cfg)" in joined


def test_16_hallusion_reference_matching_is_conservative() -> None:
    assert match_reference_answer("Yes, there are three objects.", "Yes") is True
    assert match_reference_answer("No, there are not.", "Yes") is False
    assert match_reference_answer("The answer is 3.", "3") is True
    assert match_reference_answer("The answer is 4.", "3") is False
    assert match_reference_answer("It may be yes or no depending on the image.", "Yes") is None
    assert match_reference_answer("An unclear explanation.", "Yes") is None


def test_17_notebook_04_requires_all_five_for_common_subset() -> None:
    nb = json.loads(Path("notebooks/04_evaluation.ipynb").read_text(encoding="utf-8"))
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "required_methods=METHOD_ORDER" in joined
    assert "MAX_EVAL_SAMPLES = 100" in joined
    assert "LORA_ADAPTER_PATH" in joined


def test_18_notebook_04_keeps_hallusionbench_skipped_rows_in_denominator() -> None:
    nb = json.loads(Path("notebooks/04_evaluation.ipynb").read_text(encoding="utf-8"))
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "align_predictions_to_all_samples" in joined
    assert "upstream_prediction_missing_or_ambiguous" in joined
    assert "evaluate_benchmark('hallusionbench_non_image', hb_non_image, non_image_preds)" in joined
    assert "evaluate_benchmark('hallusionbench_image', hb_image, image_preds)" in joined
