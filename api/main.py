"""FastAPI interface for HalluciGuard detection."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config.config import AppConfig
from src.detection.engine import DetectionEngine, METHOD_ORDER
from src.models.model_manager import ModelManager
from src.schemas import DetectionRequest

app = FastAPI(
    title="HalluciGuard API",
    version="1.0.0",
    description="Detect hallucinations in LLM-generated claims using five complementary detectors.",
)


class DetectPayload(BaseModel):
    claim: str = Field(..., min_length=1, description="LLM-generated claim or answer")
    context: str = Field(..., min_length=1, description="Evidence or retrieved context")
    question: str = Field(default="", description="Optional user question")
    scenario_type: Literal["qa", "rag"] = "qa"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def get_engine() -> DetectionEngine:
    config = AppConfig.load()
    manager = ModelManager(config)
    return DetectionEngine(config=config, model_manager=manager)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "halluciguard-api"}


@app.post("/detect")
def detect(payload: DetectPayload) -> Dict[str, Any]:
    """Run the five-method detection pipeline for one claim and its context."""
    try:
        engine = get_engine()
        request = DetectionRequest(
            question=payload.question,
            context=payload.context,
            answer=payload.claim,
            knowledge_chunks=[payload.context] if payload.scenario_type == "rag" else None,
            metadata={"scenario_type": payload.scenario_type},
        )
        report = engine.run(request, methods=METHOD_ORDER)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}") from exc

    score = report.consensus_hallucination_score
    verdict = report.consensus_verdict.value
    is_hallucination: Optional[bool] = None
    confidence: Optional[float] = None
    if score is not None:
        is_hallucination = bool(score >= payload.threshold)
        confidence = round(max(score, 1.0 - score), 4)

    evidence: List[Dict[str, Any]] = []
    seen = set()
    for result in report.method_results.values():
        for item in result.evidence_summary:
            key = item.text.strip().casefold()
            if key and key not in seen:
                seen.add(key)
                evidence.append(item.to_dict())

    return {
        "request_id": report.request_id,
        "is_hallucination": is_hallucination,
        "confidence": confidence,
        "hallucination_score": score,
        "verdict": verdict,
        "evidence": evidence,
        "method_results": {name: result.to_dict() for name, result in report.method_results.items()},
        "ensemble": report.metadata.get("ensemble", {}),
        "error_taxonomy": report.metadata.get("error_taxonomy", {}),
    }
