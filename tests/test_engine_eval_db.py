"""Integration tests for DetectionEngine, EvaluationEngine, and SQLite DatabaseManager."""

from __future__ import annotations

from pathlib import Path

from config.config import AppConfig
from src.database.db_manager import DatabaseManager
from src.detection.engine import DetectionEngine
from src.evaluation.metrics import EvaluationEngine
from src.schemas import ClaimResult, DatasetSample, DetectionRequest, MethodResult, MethodStatus, Verdict


def test_detection_engine_enable_disable_and_db_persistence(tmp_path: Path) -> None:
    cfg = AppConfig.load()
    # Exercise the lexical fallback deliberately in this isolated unit test.
    cfg.set("detection.factscore.require_neural_verifier", False)
    db_path = tmp_path / "test_history.db"
    cfg.set("paths.db_path", str(db_path))

    engine = DetectionEngine(config=cfg)
    engine.set_method_enabled("hhem", False)

    req = DetectionRequest(
        question="What is the capital of Vietnam?",
        context="Hanoi is the capital city of Vietnam.",
        answer="Hanoi is the capital city of Vietnam.",
        reference_samples=["Hanoi is Vietnam's capital."],
    )
    report = engine.run(req)
    assert "factscore" in report.method_results
    assert report.method_results["factscore"].status == MethodStatus.COMPLETED
    assert report.method_results["hhem"].status == MethodStatus.DISABLED
    assert report.consensus_verdict == Verdict.SUPPORTED

    db = DatabaseManager(db_path)
    saved_id = db.save_report(report)
    assert saved_id == report.request_id

    rows = db.list_analyses(search_text="Vietnam")
    assert len(rows) == 1
    detail = db.get_analysis_detail(saved_id)
    assert detail is not None
    assert len(detail["methods"]) == len(report.method_results)

    stats = db.get_dashboard_stats()
    assert stats["total_analyses"] == 1
    assert stats["supported_rate"] == 1.0

    assert db.delete_analysis(saved_id) is True
    assert db.list_analyses() == []


def test_evaluation_engine_answer_and_claim_levels(tmp_path: Path) -> None:
    samples = [
        DatasetSample("s1", "custom", "Q1", "C1", "A1", Verdict.SUPPORTED, 0, "test"),
        DatasetSample("s2", "custom", "Q2", "C2", "A2", Verdict.CONTRADICTED, 1, "test"),
        DatasetSample("s3", "custom", "Q3", "C3", "A3", Verdict.NOT_SUPPORTED, 1, "test"),
        DatasetSample("s4", "custom", "Q4", "C4", "A4", Verdict.SUPPORTED, 0, "test"),
    ]
    preds = [
        MethodResult("factscore", "FactScore", MethodStatus.COMPLETED, Verdict.SUPPORTED, 0.1, 0.9),
        MethodResult("factscore", "FactScore", MethodStatus.COMPLETED, Verdict.CONTRADICTED, 0.85, 0.15),
        MethodResult("factscore", "FactScore", MethodStatus.COMPLETED, Verdict.NOT_SUPPORTED, 0.70, 0.30),
        MethodResult("factscore", "FactScore", MethodStatus.COMPLETED, Verdict.SUPPORTED, 0.2, 0.8),
    ]

    eval_engine = EvaluationEngine(threshold=0.5)
    ans_metrics = eval_engine.evaluate_answer_level("factscore", samples, preds)
    assert ans_metrics.precision == 1.0
    assert ans_metrics.recall == 1.0
    assert ans_metrics.f1_score == 1.0
    assert ans_metrics.roc_auc == 1.0
    assert ans_metrics.confusion_matrix == [[2, 0], [0, 2]]

    claim_preds = [
        ClaimResult(1, "c1", Verdict.SUPPORTED, 0.1, 0.9, 0.9),
        ClaimResult(2, "c2", Verdict.CONTRADICTED, 0.9, 0.1, 0.9),
    ]
    claim_metrics = eval_engine.evaluate_claim_level("factscore", [0, 1], claim_preds)
    assert claim_metrics.accuracy == 1.0

    csv_path = eval_engine.export_metrics_csv([ans_metrics], tmp_path / "metrics.csv")
    json_path = eval_engine.export_metrics_json([ans_metrics], tmp_path / "metrics.json")
    assert csv_path.exists() and json_path.exists()


def test_common_subset_can_require_all_five_methods() -> None:
    sample = DatasetSample("s1", "halueval", "Q", "Context", "Answer", Verdict.SUPPORTED, 0, "test")
    completed = MethodResult("factscore", "FactScore", MethodStatus.COMPLETED, Verdict.SUPPORTED, 0.1, 0.9)
    not_ready = MethodResult("hhem", "HHEM", MethodStatus.NOT_READY, Verdict.UNCERTAIN, None, None)
    predictions = {
        "factscore": [completed],
        "selfcheckgpt": [completed],
        "hhem": [not_ready],
        "llm_judge": [completed],
        "nli": [completed],
    }

    metrics = EvaluationEngine().compare_methods_common_subset(
        [sample], predictions, required_methods=["factscore", "selfcheckgpt", "hhem", "llm_judge", "nli"]
    )

    # A not-ready method must not silently disappear from the five-method intersection.
    assert len(metrics) == 5
    assert {m.method_name for m in metrics} == set(predictions)
    assert all(m.evaluated_samples == 0 for m in metrics)
    assert all(m.f1_score is None for m in metrics)
    assert all(any("tất cả phương pháp bắt buộc" in note for note in m.notes) for m in metrics)


def test_dashboard_stats_count_claims_once_and_exclude_uncertain_from_rates(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "dashboard_stats.db")

    with db._connect() as conn:
        conn.executemany(
            """
            INSERT INTO analyses (
                id, question, context, answer, consensus_verdict,
                consensus_score, total_claims, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("a1", "Q1", "C1", "A1", Verdict.SUPPORTED.value, 0.1, 2, "2026-12-16T10:00:00+00:00", "{}"),
                ("a2", "Q2", "C2", "A2", Verdict.CONTRADICTED.value, 0.9, 1, "2026-12-16T11:00:00+00:00", "{}"),
                ("a3", "Q3", "C3", "A3", Verdict.UNCERTAIN.value, None, 1, "2026-12-16T12:00:00+00:00", "{}"),
            ],
        )
        conn.executemany(
            """
            INSERT INTO method_results (
                analysis_id, method_name, display_name, status, verdict,
                hallucination_score, support_score, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("a1", "factscore", "FactScore", "completed", Verdict.SUPPORTED.value, 0.1, 0.9, 20.0),
                ("a1", "nli", "NLI", "completed", Verdict.SUPPORTED.value, 0.1, 0.9, 25.0),
                ("a2", "factscore", "FactScore", "not_ready", Verdict.UNCERTAIN.value, None, None, 0.0),
                ("a3", "hhem", "HHEM-2.1", "error", Verdict.UNCERTAIN.value, None, None, 0.0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO claim_results (
                analysis_id, method_name, claim_index, claim_text, verdict
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                ("a1", "factscore", 1, "Earth orbits the Sun.", Verdict.SUPPORTED.value),
                ("a1", "nli", 1, "Earth orbits the Sun.", Verdict.SUPPORTED.value),
                ("a2", "factscore", 1, "The Moon is made of cheese.", Verdict.CONTRADICTED.value),
            ],
        )
        conn.execute(
            """
            INSERT INTO evaluation_runs (
                run_name, dataset_name, level, method_name, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("run_1", "test_dataset", "answer_level", "factscore",
             '{"precision": 0.8, "recall": 0.75, "f1_score": 0.77, "accuracy": 0.8, "roc_auc": 0.82}',
             "2026-12-16T13:00:00+00:00"),
        )

    stats = db.get_dashboard_stats()

    # total_claims comes from one answer-level count per analysis, not claim rows per method.
    assert stats["total_claims"] == 4
    assert stats["total_claim_checks"] == 3

    # Uncertain is tracked separately and excluded from the factual/hallucination denominator.
    assert stats["evaluated_analyses"] == 2
    assert stats["uncertain_count"] == 1
    assert stats["hallucination_rate"] == 0.5
    assert stats["supported_rate"] == 0.5
    assert stats["uncertain_rate"] == round(1 / 3, 4)

    # Claim-level counts are explicitly counts of detector verification rows.
    assert stats["claim_verdict_counts"] == {
        Verdict.SUPPORTED.value: 2,
        Verdict.CONTRADICTED.value: 1,
    }
    assert stats["method_stats"]
    assert stats["daily_trend"]
    assert stats["recent_analyses"][0]["id"] == "a3"
    assert stats["latest_evaluations"][0]["run_name"] == "run_1"
    assert stats["latest_evaluations"][0]["metrics"]["f1_score"] == 0.77


def test_ensemble_metadata_is_transparent_and_excludes_incomplete_methods() -> None:
    from src.detection.engine import DetectionEngine

    results = {
        "factscore": MethodResult(
            "factscore", "FactScore", MethodStatus.COMPLETED,
            Verdict.CONTRADICTED, 0.9, 0.1,
        ),
        "selfcheckgpt": MethodResult(
            "selfcheckgpt", "SelfCheckGPT", MethodStatus.COMPLETED,
            Verdict.CONTRADICTED, 0.8, 0.2,
        ),
        "hhem": MethodResult(
            "hhem", "HHEM", MethodStatus.NOT_READY,
            Verdict.UNCERTAIN, None, None,
        ),
    }

    details = DetectionEngine._build_ensemble_metadata(results)
    assert details["aggregation_method"] == "equal_weight_mean_and_majority_vote"
    assert details["completed_methods"] == 2
    assert details["expected_methods"] == 5
    assert details["method_votes"] == {"Contradicted": 2}
    assert details["score_count"] == 2
    assert details["excluded_methods"] == {"hhem": "not_ready"}
