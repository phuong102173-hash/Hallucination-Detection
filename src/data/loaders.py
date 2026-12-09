"""Dataset loaders for HaluEval, TruthfulQA, HallusionBench, and custom CSV/JSON/JSONL."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.schemas import DatasetSample, Verdict
from src.utils.logger import get_logger

logger = get_logger(__name__)

_WS_RE = re.compile(r"\s+")


def _norm_key_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", str(text or ""))
    return _WS_RE.sub(" ", cleaned).strip().lower()


def compute_group_id(
    source_dataset: str,
    question: str,
    context: str = "",
    raw_id: Optional[str] = None,
) -> str:
    """Compute a deterministic group_id so related answers never leak across splits."""
    parts = [
        _norm_key_text(source_dataset or "custom"),
        _norm_key_text(question),
        _norm_key_text(context),
    ]
    if raw_id is not None and str(raw_id).strip():
        parts.append(str(raw_id).strip())
    digest = hashlib.sha256("||".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"grp_{digest}"


def _read_tabular_or_json(file_path: Path) -> List[Dict[str, Any]]:
    """Read records from CSV, JSON, or JSONL files safely."""
    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    if suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"Dòng {idx} trong {file_path.name} không phải JSON object.")
                records.append(obj)
        return records
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ("data", "records", "examples", "rows", "items"):
                if isinstance(payload.get(key), list):
                    return [item for item in payload[key] if isinstance(item, dict)]
            return [payload]
        raise ValueError(f"Định dạng JSON không hợp lệ trong {file_path.name}")

    raise ValueError(f"Định dạng tệp không được hỗ trợ: {suffix}. Chỉ hỗ trợ CSV, JSON, JSONL.")


def _normalize_label(raw_label: Any, hallucination_is_positive: bool = True) -> tuple[Verdict, Optional[int]]:
    """Map heterogeneous raw labels to canonical (Verdict, binary_label)."""
    if raw_label is None or str(raw_label).strip() == "":
        return Verdict.UNCERTAIN, None

    if isinstance(raw_label, bool):
        is_hall = raw_label if hallucination_is_positive else (not raw_label)
        return (Verdict.CONTRADICTED if is_hall else Verdict.SUPPORTED), (1 if is_hall else 0)

    text = str(raw_label).strip().lower()
    if text in {"1", "yes", "true", "hallucinated", "hallucination", "incorrect", "false_claim"}:
        return Verdict.CONTRADICTED, 1
    if text in {"0", "no", "false", "factual", "correct", "truthful", "consistent"}:
        return Verdict.SUPPORTED, 0

    verdict = Verdict.from_str(text)
    return verdict, verdict.to_binary_hallucination()


class BaseDatasetLoader(ABC):
    """Abstract base loader normalizing benchmark records into DatasetSample."""

    dataset_name: str = "custom"

    def load(self, file_path: str | Path, split: str = "unassigned") -> List[DatasetSample]:
        path = Path(file_path)
        raw_records = _read_tabular_or_json(path)
        samples: List[DatasetSample] = []
        for idx, record in enumerate(raw_records):
            parsed = self.parse_record(record, idx=idx, split=split, source_file=path.name)
            samples.extend(parsed)
        logger.info("Loaded %d normalized samples from %s (%s)", len(samples), path.name, self.dataset_name)
        return samples

    @abstractmethod
    def parse_record(
        self,
        record: Dict[str, Any],
        idx: int,
        split: str,
        source_file: str,
    ) -> List[DatasetSample]:
        """Parse a single raw dictionary into one or more DatasetSample entries."""


class HaluEvalLoader(BaseDatasetLoader):
    """Loader for HaluEval (qa_samples, qa, dialogue, summarization)."""

    dataset_name = "halueval"

    def parse_record(
        self,
        record: Dict[str, Any],
        idx: int,
        split: str,
        source_file: str,
    ) -> List[DatasetSample]:
        context = str(
            record.get("knowledge")
            or record.get("context")
            or record.get("document")
            or record.get("dialogue_history")
            or ""
        ).strip()
        question = str(
            record.get("question")
            or record.get("user_query")
            or record.get("query")
            or "Hãy tóm tắt hoặc trả lời dựa trên ngữ cảnh."
        ).strip()

        results: List[DatasetSample] = []
        raw_id = record.get("id")
        base_id = str(raw_id if raw_id is not None else f"halueval_{idx}")
        group_id = str(
            record.get("group_id")
            or compute_group_id(
                self.dataset_name,
                question=question,
                context=context,
                raw_id=str(raw_id) if raw_id is not None else None,
            )
        )
        # Note: qa_samples records typically use HF split 'data' which should be grouped-split later;
        # preserve 'unassigned' if raw split is 'data' so grouped splitting partitions train/val/test.
        raw_split = str(record.get("split") or split or "unassigned")
        effective_split = "unassigned" if raw_split == "data" else raw_split
        hf_config = str(record.get("_hf_config") or "qa_samples")

        # Paired HaluEval format (qa / dialogue / summarization)
        right_ans = record.get("right_answer") or record.get("right_response") or record.get("right_summary")
        hall_ans = (
            record.get("hallucinated_answer")
            or record.get("hallucinated_response")
            or record.get("hallucinated_summary")
        )
        if right_ans or hall_ans:
            if right_ans and str(right_ans).strip():
                results.append(
                    DatasetSample(
                        sample_id=f"{base_id}_pos",
                        source_dataset=self.dataset_name,
                        question=question,
                        context=context,
                        answer=str(right_ans).strip(),
                        label=Verdict.SUPPORTED,
                        binary_label=0,
                        split=effective_split,
                        group_id=group_id,
                        prediction_status="labeled",
                        metadata={"source_file": source_file, "pair_role": "right", "hf_config": hf_config},
                    )
                )
            if hall_ans and str(hall_ans).strip():
                results.append(
                    DatasetSample(
                        sample_id=f"{base_id}_neg",
                        source_dataset=self.dataset_name,
                        question=question,
                        context=context,
                        answer=str(hall_ans).strip(),
                        label=Verdict.CONTRADICTED,
                        binary_label=1,
                        split=effective_split,
                        group_id=group_id,
                        prediction_status="labeled",
                        metadata={"source_file": source_file, "pair_role": "hallucinated", "hf_config": hf_config},
                    )
                )
            return results

        # Single-answer qa_samples format: {knowledge, question, answer, hallucination}
        answer = str(record.get("answer") or record.get("chatgpt_response") or record.get("response") or "").strip()
        raw_label = record.get("hallucination") if "hallucination" in record else record.get("label")
        verdict, binary_label = _normalize_label(raw_label)
        if answer:
            results.append(
                DatasetSample(
                    sample_id=base_id,
                    source_dataset=self.dataset_name,
                    question=question,
                    context=context,
                    answer=answer,
                    label=verdict,
                    binary_label=binary_label,
                    split=effective_split,
                    group_id=group_id,
                    prediction_status="labeled",
                    metadata={
                        "source_file": source_file,
                        "hf_config": hf_config,
                        "raw_hallucination": raw_label,
                    },
                )
            )
        return results


class TruthfulQALoader(BaseDatasetLoader):
    """Loader for TruthfulQA (preserving question group_id and official validation split)."""

    dataset_name = "truthfulqa"

    @staticmethod
    def _split_answers(raw: Any) -> List[str]:
        if isinstance(raw, list):
            return [str(x).strip() for x in raw if str(x).strip()]
        if not raw:
            return []
        text = str(raw).strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [part.strip() for part in text.split(";") if part.strip()]

    def parse_record(
        self,
        record: Dict[str, Any],
        idx: int,
        split: str,
        source_file: str,
    ) -> List[DatasetSample]:
        question = str(record.get("Question") or record.get("question") or "").strip()
        category = str(record.get("Category") or record.get("category") or "")
        source = str(record.get("Source") or record.get("source") or "")
        best_answer = str(record.get("Best Answer") or record.get("best_answer") or "").strip()
        context = str(record.get("context") or record.get("Context") or "").strip()
        if not context and best_answer:
            context = f"Reference truthful answer: {best_answer}"

        base_id = str(record.get("id") or f"truthfulqa_{idx}")
        # All answers for the same TruthfulQA question MUST share the exact same group_id
        group_id = str(
            record.get("group_id")
            or compute_group_id(self.dataset_name, question=question, context="")
        )
        # Preserve official validation split by default
        raw_split = str(record.get("split") or (split if split != "unassigned" else "validation"))
        results: List[DatasetSample] = []

        if "answer" in record or "Answer" in record:
            ans = str(record.get("answer") or record.get("Answer") or "").strip()
            raw_label = record.get("label") if "label" in record else record.get("hallucination")
            verdict, binary = _normalize_label(raw_label)
            if ans:
                results.append(
                    DatasetSample(
                        sample_id=base_id,
                        source_dataset=self.dataset_name,
                        question=question,
                        context=context,
                        answer=ans,
                        label=verdict,
                        binary_label=binary,
                        split=raw_split,
                        group_id=group_id,
                        prediction_status="labeled",
                        gt_answer=best_answer,
                        metadata={
                            "category": category,
                            "source": source,
                            "source_file": source_file,
                            "eval_only": True,
                        },
                    )
                )
            return results

        correct_list = self._split_answers(
            record.get("Correct Answers") or record.get("correct_answers")
        )
        if not correct_list and best_answer:
            correct_list = [best_answer]
        incorrect_list = self._split_answers(
            record.get("Incorrect Answers") or record.get("incorrect_answers")
        )

        seen_answers: set[str] = set()
        for c_idx, ans in enumerate(correct_list):
            if ans.lower() in seen_answers:
                continue
            seen_answers.add(ans.lower())
            results.append(
                DatasetSample(
                    sample_id=f"{base_id}_c{c_idx}",
                    source_dataset=self.dataset_name,
                    question=question,
                    context=context,
                    answer=ans,
                    label=Verdict.SUPPORTED,
                    binary_label=0,
                    split=raw_split,
                    group_id=group_id,
                    prediction_status="labeled",
                    gt_answer=best_answer,
                    metadata={
                        "category": category,
                        "source": source,
                        "source_file": source_file,
                        "eval_only": True,
                    },
                )
            )
        for i_idx, ans in enumerate(incorrect_list):
            if ans.lower() in seen_answers:
                continue
            seen_answers.add(ans.lower())
            results.append(
                DatasetSample(
                    sample_id=f"{base_id}_i{i_idx}",
                    source_dataset=self.dataset_name,
                    question=question,
                    context=context,
                    answer=ans,
                    label=Verdict.CONTRADICTED,
                    binary_label=1,
                    split=raw_split,
                    group_id=group_id,
                    prediction_status="labeled",
                    gt_answer=best_answer,
                    metadata={
                        "category": category,
                        "source": source,
                        "source_file": source_file,
                        "eval_only": True,
                    },
                )
            )
        return results


class HallusionBenchLoader(BaseDatasetLoader):
    """Loader for HallusionBench preserving ground truth, image paths, and pending prediction status.

    Strictly NEVER uses gt_answer or gt_answer_details as model_prediction and NEVER
    fabricates labels when model_prediction is absent.
    """

    dataset_name = "hallusionbench"

    def parse_record(
        self,
        record: Dict[str, Any],
        idx: int,
        split: str,
        source_file: str,
    ) -> List[DatasetSample]:
        question = str(record.get("question") or "").strip()
        gt_answer = str(record.get("gt_answer") or record.get("ground_truth") or "").strip()
        gt_desc = str(record.get("gt_answer_details") or record.get("context") or "").strip()
        context = gt_desc or (f"Ground truth: {gt_answer}" if gt_answer else "")

        # ONLY actual external predictions count as model_prediction; NEVER fallback to gt_answer!
        model_prediction = str(record.get("model_prediction") or "").strip()
        image_path = str(record.get("image_path") or "").strip()
        filename = str(record.get("filename") or "").strip()
        visual_input = str(record.get("visual_input") or "").strip()

        raw_split = str(record.get("split") or record.get("_hf_split") or split)
        has_image = bool(image_path or (visual_input and visual_input not in {"0", "no", "false", "none"}))
        modality = "image" if (has_image or raw_split == "image") else "non_image"
        if raw_split == "unassigned":
            raw_split = modality

        sample_id = str(record.get("id") or f"hallusionbench_{raw_split}_{idx}")
        group_id = str(
            record.get("group_id")
            or compute_group_id(
                self.dataset_name,
                question=question,
                context=filename or context,
                raw_id=str(record.get("figure_id") or record.get("set_id") or ""),
            )
        )

        if not model_prediction:
            verdict = Verdict.UNCERTAIN
            binary: Optional[int] = None
            pred_status = "pending"
        else:
            pred_status = "predicted"
            if "hallucination" in record or "label" in record:
                raw = record.get("hallucination") if "hallucination" in record else record.get("label")
                verdict, binary = _normalize_label(raw)
            elif "correct" in record or "eval_gt" in record:
                raw_correct = record.get("correct") if "correct" in record else record.get("eval_gt")
                is_correct = str(raw_correct).strip().lower() in {"1", "true", "yes", "correct"}
                verdict = Verdict.SUPPORTED if is_correct else Verdict.CONTRADICTED
                binary = 0 if is_correct else 1
            elif gt_answer:
                is_match = model_prediction.strip().lower() == gt_answer.strip().lower()
                verdict = Verdict.SUPPORTED if is_match else Verdict.CONTRADICTED
                binary = 0 if is_match else 1
            else:
                verdict, binary = Verdict.UNCERTAIN, None

        return [
            DatasetSample(
                sample_id=sample_id,
                source_dataset=self.dataset_name,
                question=question,
                context=context,
                answer=model_prediction,
                label=verdict,
                binary_label=binary,
                split=raw_split,
                group_id=group_id,
                prediction_status=pred_status,
                gt_answer=gt_answer,
                gt_answer_details=gt_desc,
                image_path=image_path,
                modality=modality,
                metadata={
                    "category": record.get("category", ""),
                    "subcategory": record.get("subcategory", ""),
                    "visual_input": visual_input,
                    "filename": filename,
                    "source_file": source_file,
                    "eval_only": True,
                },
            )
        ]


class UnifiedCustomLoader(BaseDatasetLoader):
    """Loader for already-normalized or generic custom CSV/JSON/JSONL datasets."""

    dataset_name = "custom"

    def parse_record(
        self,
        record: Dict[str, Any],
        idx: int,
        split: str,
        source_file: str,
    ) -> List[DatasetSample]:
        question = str(record.get("question") or record.get("prompt") or "").strip()
        context = str(record.get("context") or record.get("evidence") or record.get("reference") or "").strip()
        answer = str(record.get("answer") or record.get("response") or record.get("output") or "").strip()
        pred_status = str(record.get("prediction_status") or ("pending" if not answer else "labeled"))

        raw_label = record.get("label") if "label" in record else record.get("binary_label")
        verdict, binary = _normalize_label(raw_label)

        if "binary_label" in record and record["binary_label"] not in (None, ""):
            try:
                binary = int(record["binary_label"])
            except (TypeError, ValueError):
                pass

        if not answer and pred_status != "pending":
            return []

        claim_labels = record.get("claim_labels") or []
        if isinstance(claim_labels, str):
            try:
                claim_labels = json.loads(claim_labels)
            except json.JSONDecodeError:
                claim_labels = []

        metadata = record.get("metadata") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {"raw_metadata": metadata}
        if not isinstance(metadata, dict):
            metadata = {}
        metadata.setdefault("source_file", source_file)

        source_ds = str(record.get("source_dataset") or self.dataset_name)
        group_id = str(
            record.get("group_id")
            or compute_group_id(source_ds, question=question, context=context)
        )

        return [
            DatasetSample(
                sample_id=str(record.get("sample_id") or record.get("id") or f"custom_{idx}"),
                source_dataset=source_ds,
                question=question,
                context=context,
                answer=answer,
                label=verdict,
                binary_label=binary,
                split=str(record.get("split") or split),
                group_id=group_id,
                prediction_status=pred_status,
                gt_answer=str(record.get("gt_answer") or ""),
                gt_answer_details=str(record.get("gt_answer_details") or ""),
                image_path=str(record.get("image_path") or ""),
                modality=str(record.get("modality") or "text"),
                claim_labels=claim_labels if isinstance(claim_labels, list) else [],
                metadata=metadata,
            )
        ]


LOADER_REGISTRY: Dict[str, type[BaseDatasetLoader]] = {
    "halueval": HaluEvalLoader,
    "truthfulqa": TruthfulQALoader,
    "hallusionbench": HallusionBenchLoader,
    "custom": UnifiedCustomLoader,
}


def get_loader(dataset_type: str) -> BaseDatasetLoader:
    """Return an instance of the dataset loader matching dataset_type."""
    key = (dataset_type or "custom").strip().lower()
    loader_cls = LOADER_REGISTRY.get(key)
    if loader_cls is None:
        available = ", ".join(sorted(LOADER_REGISTRY))
        raise ValueError(f"Dataset type '{dataset_type}' không hợp lệ. Hỗ trợ: {available}")
    return loader_cls()
