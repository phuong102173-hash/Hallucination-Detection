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


def ensure_required_models_loaded(engine: DetectionEngine) -> Dict[str, str]:
    """Load local NLI and HHEM checkpoints into this API process on first use.

    NLI also enables the neural similarity backend required by SelfCheckGPT.
    The API deliberately does not load the optional embedding model when NLI is
    available, avoiding duplicate memory use on CPU-only machines.
    """
    manager = engine.model_manager
    load_errors: Dict[str, str] = {}
    for key in ("nli", "hhem"):
        if manager.is_loaded(key):
            continue
        try:
            record = manager.load_model(key, local_files_only=True)
            if record.status != "loaded":
                load_errors[key] = record.last_error or f"Model {key} không chuyển sang trạng thái loaded."
        except Exception as exc:
            load_errors[key] = f"{type(exc).__name__}: {exc}"
    return load_errors


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "halluciguard-api"}


@app.get("/readiness")
def readiness() -> Dict[str, Any]:
    """Report readiness in the API process without starting a detection request."""
    engine = get_engine()
    load_errors = ensure_required_models_loaded(engine)
    statuses = engine.check_all_readiness()
    return {
        "expected_methods": len(METHOD_ORDER),
        "ready_methods": sum(1 for item in statuses.values() if item.is_ready),
        "methods": {
            name: {
                "is_ready": item.is_ready,
                "model_id": item.model_id,
                "device": item.device,
                "reason": item.reason,
            }
            for name, item in statuses.items()
        },
        "model_load_errors": load_errors,
    }


@app.post("/detect")
def detect(payload: DetectPayload) -> Dict[str, Any]:
    """Run the five-method detection pipeline for one claim and its context."""
    try:
        engine = get_engine()
        model_load_errors = ensure_required_models_loaded(engine)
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
    ensemble = report.metadata.get("ensemble", {})
    expected_methods = int(ensemble.get("expected_methods", len(METHOD_ORDER)))
    completed_methods = int(ensemble.get("completed_methods", 0))
    is_complete = completed_methods == expected_methods
    # Never expose a partial ensemble score as a final binary decision.
    is_hallucination: Optional[bool] = None
    confidence: Optional[float] = None
    if score is not None and is_complete:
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
        "verdict": verdict if is_complete else "Incomplete",
        "evaluation_status": {
            "is_complete": is_complete,
            "completed_methods": completed_methods,
            "expected_methods": expected_methods,
            "message": "All detectors completed." if is_complete else "Partial result only; no final ensemble decision was produced.",
        },
        "model_load_errors": model_load_errors,
        "evidence": evidence,
        "method_results": {name: result.to_dict() for name, result in report.method_results.items()},
        "ensemble": ensemble,
        "error_taxonomy": report.metadata.get("error_taxonomy", {}),
    }
