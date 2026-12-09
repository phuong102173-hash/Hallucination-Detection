"""Evaluation engine supporting Answer-level and Claim-level metrics and method comparison."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.schemas import ClaimResult, DatasetSample, MethodResult, MethodStatus, Verdict


@dataclass
class EvaluationMetrics:
    """Computed binary classification metrics for hallucination detection."""

    method_name: str
    level: str  # answer_level | claim_level
    total_samples: int
    evaluated_samples: int
    skipped_samples: int
    precision: Optional[float]
    recall: Optional[float]
    f1_score: Optional[float]
    accuracy: Optional[float]
    roc_auc: Optional[float]
    confusion_matrix: Optional[List[List[int]]]  # [[TN, FP], [FN, TP]]
    threshold: float
    positive_verdicts: List[str]
    skip_reasons: Dict[str, int] = field(default_factory=dict)
    evaluation_status: str = "evaluated"  # evaluated | not_ready | no_valid_samples
    notes: List[str] = field(default_factory=list)
    benchmark: str = ""
    comparison_scope: str = "all_available"  # all_available | common_subset
    methods_included: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvaluationEngine:
    """Evaluates hallucination detectors at answer-level and claim-level."""

    def __init__(
        self,
        threshold: float = 0.5,
        positive_verdicts: Optional[Sequence[str]] = None,
    ) -> None:
        self.threshold = float(threshold)
        self.positive_verdicts = list(
            positive_verdicts or [Verdict.CONTRADICTED.value, Verdict.NOT_SUPPORTED.value]
        )

    def map_prediction_to_binary(
        self,
        verdict: Verdict,
        hallucination_score: Optional[float],
    ) -> Optional[int]:
        """Map a prediction's score or verdict to binary label (1 = hallucinated, 0 = factual).

        Priority:
        1. If hallucination_score is available, compare `hallucination_score >= self.threshold`.
        2. Otherwise map Verdict using `self.positive_verdicts`.
           `Uncertain` returns None (never coerced into factual or hallucination).
        """
        if hallucination_score is not None:
            return 1 if float(hallucination_score) >= self.threshold else 0
        return verdict.to_binary_hallucination(self.positive_verdicts)

    def compute_binary_metrics(
        self,
        method_name: str,
        level: str,
        y_true: List[int],
        y_pred: List[int],
        y_scores: Optional[List[float]] = None,
        total_samples: Optional[int] = None,
        skip_reasons: Optional[Dict[str, int]] = None,
        notes: Optional[List[str]] = None,
    ) -> EvaluationMetrics:
        """Compute Precision, Recall, F1, Accuracy, Confusion Matrix, and ROC-AUC."""
        total = total_samples if total_samples is not None else len(y_true)
        evaluated = len(y_true)
        skipped = max(0, total - evaluated)
        note_list = list(notes or [])
        reasons = dict(skip_reasons or {})

        if evaluated == 0:
            if reasons.get("method_not_ready", 0) == total and total > 0:
                eval_status = "not_ready"
                note_list.append("Phương pháp ở trạng thái NOT_READY nên không tính metric.")
            else:
                eval_status = "no_valid_samples"
                note_list.append("Không có mẫu hợp lệ (có nhãn ground truth và dự đoán hoàn tất).")
            return EvaluationMetrics(
                method_name=method_name,
                level=level,
                total_samples=total,
                evaluated_samples=0,
                skipped_samples=skipped,
                precision=None,
                recall=None,
                f1_score=None,
                accuracy=None,
                roc_auc=None,
                confusion_matrix=None,
                threshold=self.threshold,
                positive_verdicts=self.positive_verdicts,
                skip_reasons=reasons,
                evaluation_status=eval_status,
                notes=note_list,
            )

        prec = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
        rec = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
        f1 = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
        acc = round(float(accuracy_score(y_true, y_pred)), 4)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

        roc_auc: Optional[float] = None
        if y_scores and len(y_scores) == len(y_true):
            if len(set(y_true)) >= 2:
                roc_auc = round(float(roc_auc_score(y_true, y_scores)), 4)
            else:
                note_list.append("Không thể tính ROC-AUC vì ground truth chỉ chứa một lớp.")
        else:
            note_list.append("Thiếu điểm liên tục (hallucination_score) cho ROC-AUC.")

        return EvaluationMetrics(
            method_name=method_name,
            level=level,
            total_samples=total,
            evaluated_samples=evaluated,
            skipped_samples=skipped,
            precision=prec,
            recall=rec,
            f1_score=f1,
            accuracy=acc,
            roc_auc=roc_auc,
            confusion_matrix=cm,
            threshold=self.threshold,
            positive_verdicts=self.positive_verdicts,
            skip_reasons=reasons,
            evaluation_status="evaluated",
            notes=note_list,
        )

    def evaluate_answer_level(
        self,
        method_name: str,
        samples: Sequence[DatasetSample],
        predictions: Sequence[MethodResult],
    ) -> EvaluationMetrics:
        """Evaluate a single method's answer-level predictions against labeled DatasetSamples."""
        if len(samples) != len(predictions):
            raise ValueError("Số lượng mẫu ground truth và số lượng dự đoán phải bằng nhau.")

        y_true: List[int] = []
        y_pred: List[int] = []
        y_scores: List[float] = []
        has_all_scores = True
        notes: List[str] = []
        skip_reasons: Dict[str, int] = {}

        def _bump(reason: str) -> None:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

        for sample, pred in zip(samples, predictions):
            if sample.prediction_status == "pending" or sample.binary_label is None:
                _bump("missing_ground_truth_or_pending")
                continue
            if pred.status == MethodStatus.NOT_READY:
                _bump("method_not_ready")
                continue
            if pred.status == MethodStatus.DISABLED:
                _bump("method_disabled")
                continue
            if pred.status == MethodStatus.ERROR:
                _bump("method_error")
                continue
            if pred.status != MethodStatus.COMPLETED:
                _bump("incomplete_prediction")
                continue

            mapped_pred = self.map_prediction_to_binary(pred.verdict, pred.hallucination_score)
            if mapped_pred is None:
                _bump("uncertain_prediction")
                continue

            y_true.append(int(sample.binary_label))
            y_pred.append(mapped_pred)
            if pred.hallucination_score is not None:
                y_scores.append(float(pred.hallucination_score))
            else:
                has_all_scores = False

        return self.compute_binary_metrics(
            method_name=method_name,
            level="answer_level",
            y_true=y_true,
            y_pred=y_pred,
            y_scores=y_scores if has_all_scores and y_scores else None,
            total_samples=len(samples),
            skip_reasons=skip_reasons,
            notes=notes,
        )

    def evaluate_claim_level(
        self,
        method_name: str,
        ground_truth_labels: Sequence[int],
        predicted_claims: Sequence[ClaimResult],
    ) -> EvaluationMetrics:
        """Evaluate claim-level predictions against real binary claim labels (1=hallucinated, 0=factual)."""
        if len(ground_truth_labels) != len(predicted_claims):
            raise ValueError("Số lượng nhãn claim ground truth và claim dự đoán phải bằng nhau.")

        y_true: List[int] = []
        y_pred: List[int] = []
        y_scores: List[float] = []
        has_all_scores = True
        skip_reasons: Dict[str, int] = {}

        for gt, claim in zip(ground_truth_labels, predicted_claims):
            if gt not in (0, 1):
                skip_reasons["missing_claim_ground_truth"] = skip_reasons.get("missing_claim_ground_truth", 0) + 1
                continue
            mapped = self.map_prediction_to_binary(claim.verdict, claim.hallucination_score)
            if mapped is None:
                skip_reasons["uncertain_claim"] = skip_reasons.get("uncertain_claim", 0) + 1
                continue
            y_true.append(int(gt))
            y_pred.append(mapped)
            if claim.hallucination_score is not None:
                y_scores.append(float(claim.hallucination_score))
            else:
                has_all_scores = False

        return self.compute_binary_metrics(
            method_name=method_name,
            level="claim_level",
            y_true=y_true,
            y_pred=y_pred,
            y_scores=y_scores if has_all_scores and y_scores else None,
            total_samples=len(ground_truth_labels),
            skip_reasons=skip_reasons,
        )

    def evaluate_claim_level_from_samples(
        self,
        method_name: str,
        samples: Sequence[DatasetSample],
        predictions: Sequence[MethodResult],
    ) -> EvaluationMetrics:
        """Compute claim-level metrics ONLY if samples contain real ground-truth claim_labels."""
        if len(samples) != len(predictions):
            raise ValueError("Số lượng mẫu và dự đoán phải bằng nhau.")

        gt_labels: List[int] = []
        pred_claims: List[ClaimResult] = []
        for sample, pred in zip(samples, predictions):
            if not sample.claim_labels or pred.status != MethodStatus.COMPLETED:
                continue
            if len(sample.claim_labels) != len(pred.claims):
                continue
            for gt_item, pred_claim in zip(sample.claim_labels, pred.claims):
                lbl = gt_item.get("binary_label")
                if lbl in (0, 1):
                    gt_labels.append(int(lbl))
                    pred_claims.append(pred_claim)

        if not gt_labels:
            return EvaluationMetrics(
                method_name=method_name,
                level="claim_level",
                total_samples=len(samples),
                evaluated_samples=0,
                skipped_samples=len(samples),
                precision=None,
                recall=None,
                f1_score=None,
                accuracy=None,
                roc_auc=None,
                confusion_matrix=None,
                threshold=self.threshold,
                positive_verdicts=self.positive_verdicts,
                skip_reasons={"no_claim_level_annotations": len(samples)},
                evaluation_status="no_valid_samples",
                notes=["Dataset không có annotation claim-level thực sự; không tạo claim-level metrics giả."],
            )
        return self.evaluate_claim_level(method_name, gt_labels, pred_claims)

    def compare_methods(
        self,
        samples: Sequence[DatasetSample],
        predictions_by_method: Dict[str, Sequence[MethodResult]],
    ) -> List[EvaluationMetrics]:
        """Evaluate and compare multiple methods on the same dataset."""
        results: List[EvaluationMetrics] = []
        for method_name, preds in predictions_by_method.items():
            results.append(self.evaluate_answer_level(method_name, samples, preds))
        return results

    def compare_methods_common_subset(
        self,
        samples: Sequence[DatasetSample],
        predictions_by_method: Dict[str, Sequence[MethodResult]],
        required_methods: Optional[Sequence[str]] = None,
    ) -> List[EvaluationMetrics]:
        """Compare methods on the exact intersection where every required method completed.

        When ``required_methods`` is omitted, methods with at least one completed
        prediction are considered active for backward compatibility. For a formal
        five-method benchmark, pass the full method list explicitly; a method that
        is not ready must not silently disappear from the common-subset comparison.
        """
        methods = list(required_methods) if required_methods is not None else [
            method
            for method, preds in predictions_by_method.items()
            if any(pred.status == MethodStatus.COMPLETED for pred in preds)
        ]
        if not methods:
            return []
        missing = [method for method in methods if method not in predictions_by_method]
        if missing:
            raise KeyError(f"Thiếu predictions cho các phương pháp bắt buộc: {missing}")
        for method in methods:
            if len(predictions_by_method[method]) != len(samples):
                raise ValueError(
                    f"Số lượng dự đoán của {method} không khớp số lượng mẫu: "
                    f"{len(predictions_by_method[method])} != {len(samples)}"
                )

        common_indices: List[int] = []
        for idx, sample in enumerate(samples):
            if sample.prediction_status == "pending" or sample.binary_label is None:
                continue
            all_ok = True
            for method in methods:
                pred = predictions_by_method[method][idx]
                if pred.status != MethodStatus.COMPLETED:
                    all_ok = False
                    break
                if self.map_prediction_to_binary(pred.verdict, pred.hallucination_score) is None:
                    all_ok = False
                    break
            if all_ok:
                common_indices.append(idx)

        common_samples = [samples[i] for i in common_indices]
        subset_predictions = {
            method: [predictions_by_method[method][i] for i in common_indices]
            for method in methods
        }
        metrics = self.compare_methods(common_samples, subset_predictions)
        if not common_indices:
            for metric in metrics:
                metric.notes.append(
                    "Không có mẫu nào được hoàn thành bởi tất cả phương pháp bắt buộc: "
                    + ", ".join(methods)
                )
        return metrics

    @staticmethod
    def export_metrics_json(metrics_list: Sequence[EvaluationMetrics], output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([m.to_dict() for m in metrics_list], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def export_metrics_csv(metrics_list: Sequence[EvaluationMetrics], output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "benchmark",
            "comparison_scope",
            "methods_included",
            "method_name",
            "level",
            "evaluation_status",
            "total_samples",
            "evaluated_samples",
            "skipped_samples",
            "precision",
            "recall",
            "f1_score",
            "accuracy",
            "roc_auc",
            "confusion_matrix",
            "threshold",
            "positive_verdicts",
            "skip_reasons",
            "notes",
        ]
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for item in metrics_list:
                row = item.to_dict()
                row["confusion_matrix"] = json.dumps(row["confusion_matrix"])
                row["methods_included"] = json.dumps(row["methods_included"], ensure_ascii=False)
                row["positive_verdicts"] = json.dumps(row["positive_verdicts"], ensure_ascii=False)
                row["skip_reasons"] = json.dumps(row["skip_reasons"], ensure_ascii=False)
                row["notes"] = "; ".join(row["notes"])
                writer.writerow(row)
        return path
