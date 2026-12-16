"""SQLite persistence manager for analyses, claims, method results, and evaluations."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.schemas import DetectionReport, MethodStatus, Verdict


class DatabaseManager:
    """Manages SQLite storage for detection history, claims, and benchmark evaluations."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    context TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    consensus_verdict TEXT NOT NULL,
                    consensus_score REAL,
                    total_claims INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT
                );

                CREATE TABLE IF NOT EXISTS method_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id TEXT NOT NULL,
                    method_name TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    hallucination_score REAL,
                    support_score REAL,
                    explanation TEXT,
                    latency_ms REAL DEFAULT 0.0,
                    model_id TEXT,
                    error_message TEXT,
                    raw_json TEXT,
                    FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS claim_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id TEXT NOT NULL,
                    method_name TEXT NOT NULL,
                    claim_index INTEGER NOT NULL,
                    claim_text TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    hallucination_score REAL,
                    support_score REAL,
                    confidence REAL,
                    evidence_json TEXT,
                    reasoning TEXT,
                    FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_name TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    level TEXT NOT NULL,
                    method_name TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_report(self, report: DetectionReport) -> str:
        """Persist a full DetectionReport and all nested method and claim results."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    id, question, context, answer, consensus_verdict,
                    consensus_score, total_claims, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.request_id,
                    report.question,
                    report.context,
                    report.answer,
                    report.consensus_verdict.value,
                    report.consensus_hallucination_score,
                    report.total_claims,
                    report.created_at,
                    json.dumps(report.metadata, ensure_ascii=False),
                ),
            )
            conn.execute("DELETE FROM method_results WHERE analysis_id = ?", (report.request_id,))
            conn.execute("DELETE FROM claim_results WHERE analysis_id = ?", (report.request_id,))

            for method_name, res in report.method_results.items():
                conn.execute(
                    """
                    INSERT INTO method_results (
                        analysis_id, method_name, display_name, status, verdict,
                        hallucination_score, support_score, explanation, latency_ms,
                        model_id, error_message, raw_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.request_id,
                        method_name,
                        res.display_name,
                        res.status.value,
                        res.verdict.value,
                        res.hallucination_score,
                        res.support_score,
                        res.explanation,
                        res.latency_ms,
                        res.model_id,
                        res.error_message,
                        json.dumps(res.to_dict(), ensure_ascii=False),
                    ),
                )

                for claim in res.claims:
                    conn.execute(
                        """
                        INSERT INTO claim_results (
                            analysis_id, method_name, claim_index, claim_text, verdict,
                            hallucination_score, support_score, confidence, evidence_json, reasoning
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            report.request_id,
                            method_name,
                            claim.claim_id,
                            claim.claim_text,
                            claim.verdict.value,
                            claim.hallucination_score,
                            claim.support_score,
                            claim.confidence,
                            json.dumps([e.to_dict() for e in claim.evidence], ensure_ascii=False),
                            claim.reasoning,
                        ),
                    )
        return report.request_id

    def list_analyses(
        self,
        search_text: str = "",
        verdict_filter: Optional[str] = None,
        method_filter: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Query stored analysis runs with optional text search and filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if search_text.strip():
            like = f"%{search_text.strip()}%"
            clauses.append("(a.question LIKE ? OR a.answer LIKE ? OR a.context LIKE ?)")
            params.extend([like, like, like])
        if verdict_filter and verdict_filter != "All":
            clauses.append("a.consensus_verdict = ?")
            params.append(verdict_filter)
        if method_filter and method_filter != "All":
            clauses.append(
                "EXISTS (SELECT 1 FROM method_results mr WHERE mr.analysis_id = a.id AND mr.method_name = ? AND mr.status = ?)"
            )
            params.extend([method_filter, MethodStatus.COMPLETED.value])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT a.*
            FROM analyses a
            {where_sql}
            ORDER BY a.created_at DESC
            LIMIT ?
        """
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_analysis_detail(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a stored analysis along with its method_results and claim_results."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
            if row is None:
                return None
            methods = conn.execute(
                "SELECT * FROM method_results WHERE analysis_id = ? ORDER BY id ASC",
                (analysis_id,),
            ).fetchall()
            claims = conn.execute(
                "SELECT * FROM claim_results WHERE analysis_id = ? ORDER BY method_name, claim_index ASC",
                (analysis_id,),
            ).fetchall()
            return {
                "analysis": dict(row),
                "methods": [dict(m) for m in methods],
                "claims": [dict(c) for c in claims],
            }

    def delete_analysis(self, analysis_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
            return cur.rowcount > 0

    def clear_history(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM analyses")
            return cur.rowcount

    def get_dashboard_stats(self) -> Dict[str, Any]:
        """Compute dashboard aggregates without multiplying claims by detector count."""
        with self._connect() as conn:
            total_analyses = int(
                conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            )
            # analyses.total_claims is recorded once per answer; claim_results contains
            # one row per detector and therefore must not be summed as unique claims.
            total_claims = int(
                conn.execute("SELECT COALESCE(SUM(total_claims), 0) FROM analyses").fetchone()[0]
            )
            total_claim_checks = int(
                conn.execute("SELECT COUNT(*) FROM claim_results").fetchone()[0]
            )

            verdict_rows = conn.execute(
                "SELECT consensus_verdict, COUNT(*) AS cnt FROM analyses GROUP BY consensus_verdict"
            ).fetchall()
            verdict_counts = {r["consensus_verdict"]: int(r["cnt"]) for r in verdict_rows}

            # Uncertain answers are reported separately and excluded from the
            # denominator of factual / hallucination rates.
            supported_count = verdict_counts.get(Verdict.SUPPORTED.value, 0)
            contradicted_count = verdict_counts.get(Verdict.CONTRADICTED.value, 0)
            not_supported_count = verdict_counts.get(Verdict.NOT_SUPPORTED.value, 0)
            uncertain_count = verdict_counts.get(Verdict.UNCERTAIN.value, 0)
            hallucinated_count = contradicted_count + not_supported_count
            evaluated_analyses = supported_count + hallucinated_count
            hallucination_rate = (
                hallucinated_count / evaluated_analyses if evaluated_analyses else None
            )
            supported_rate = (
                supported_count / evaluated_analyses if evaluated_analyses else None
            )
            uncertain_rate = uncertain_count / total_analyses if total_analyses else None

            method_rows = conn.execute(
                """
                SELECT
                    method_name,
                    display_name,
                    COUNT(*) AS run_count,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_count,
                    SUM(CASE WHEN status = 'not_ready' THEN 1 ELSE 0 END) AS not_ready_count,
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_count,
                    SUM(CASE WHEN status = 'disabled' THEN 1 ELSE 0 END) AS disabled_count,
                    ROUND(
                        1.0 * SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END)
                        / NULLIF(COUNT(*), 0), 4
                    ) AS completion_rate,
                    AVG(CASE WHEN status = 'completed' THEN hallucination_score END) AS avg_hallucination_score,
                    AVG(CASE WHEN status = 'completed' THEN support_score END) AS avg_support_score,
                    AVG(CASE WHEN status = 'completed' THEN latency_ms END) AS avg_latency_ms
                FROM method_results
                GROUP BY method_name, display_name
                ORDER BY method_name
                """
            ).fetchall()

            claim_verdict_rows = conn.execute(
                "SELECT verdict, COUNT(*) AS cnt FROM claim_results GROUP BY verdict"
            ).fetchall()

            daily_trend_rows = conn.execute(
                """
                SELECT
                    date(created_at) AS analysis_date,
                    COUNT(*) AS analysis_count
                FROM analyses
                WHERE date(created_at) >= date('now', '-29 days')
                GROUP BY date(created_at)
                ORDER BY analysis_date
                """
            ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT id, created_at, consensus_verdict, consensus_score,
                       total_claims, question
                FROM analyses
                ORDER BY created_at DESC
                LIMIT 10
                """
            ).fetchall()

        return {
            "total_analyses": total_analyses,
            "total_claims": total_claims,
            "total_claim_checks": total_claim_checks,
            "evaluated_analyses": evaluated_analyses,
            "uncertain_count": uncertain_count,
            "uncertain_rate": round(uncertain_rate, 4) if uncertain_rate is not None else None,
            "hallucination_rate": round(hallucination_rate, 4) if hallucination_rate is not None else None,
            "supported_rate": round(supported_rate, 4) if supported_rate is not None else None,
            "verdict_counts": verdict_counts,
            "claim_verdict_counts": {r["verdict"]: int(r["cnt"]) for r in claim_verdict_rows},
            "method_stats": [dict(r) for r in method_rows],
            "daily_trend": [dict(r) for r in daily_trend_rows],
            "recent_analyses": [dict(r) for r in recent_rows],
            "latest_evaluations": self.list_evaluation_runs(limit=10),
        }

    def save_evaluation_run(
        self,
        run_name: str,
        dataset_name: str,
        level: str,
        method_name: str,
        metrics_dict: Dict[str, Any],
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO evaluation_runs (run_name, dataset_name, level, method_name, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_name,
                    dataset_name,
                    level,
                    method_name,
                    json.dumps(metrics_dict, ensure_ascii=False),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_evaluation_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            parsed: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                try:
                    item["metrics"] = json.loads(item["metrics_json"])
                except json.JSONDecodeError:
                    item["metrics"] = {}
                parsed.append(item)
            return parsed
