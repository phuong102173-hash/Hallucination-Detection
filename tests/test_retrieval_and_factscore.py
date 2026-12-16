"""Tests for claim extraction, hybrid retrieval, and FactScore verification."""

from __future__ import annotations

from config.config import AppConfig
from src.detection.factscore import FactScoreDetector
from src.models.model_manager import ModelManager
from src.retrieval.claim_extractor import ClaimExtractor
from src.retrieval.retriever import EvidenceRetriever
from src.schemas import DetectionRequest, MethodStatus, Verdict


def test_claim_extractor_decomposes_compound_sentences() -> None:
    extractor = ClaimExtractor()
    answer = "Marie Curie was born in Warsaw and won two Nobel Prizes. She discovered polonium in 1898."
    claims = extractor.extract_claims(answer)
    assert len(claims) == 3
    assert any("born in Warsaw" in c for c in claims)
    assert any("Marie Curie won two Nobel Prizes" in c for c in claims)


def test_evidence_retriever_ranks_relevant_passage_first() -> None:
    retriever = EvidenceRetriever()
    context = (
        "Mount Everest is the highest mountain on Earth at 8848 meters. "
        "The Amazon River flows through South America. "
        "Python was created by Guido van Rossum in 1991."
    )
    results = retriever.retrieve("Who created Python?", context=context, top_k=2)
    assert len(results) >= 1
    assert "Guido van Rossum" in results[0].text


def test_factscore_distinguishes_supported_contradicted_not_supported() -> None:
    cfg = AppConfig.load()
    # This test intentionally covers the approximate lexical fallback; production defaults require a neural verifier.
    cfg.set("detection.factscore.require_neural_verifier", False)
    detector = FactScoreDetector(config=cfg, model_manager=ModelManager(cfg))

    # Supported case
    req_ok = DetectionRequest(
        question="Where is the Eiffel Tower and when was it built?",
        context="The Eiffel Tower is located in Paris. It was completed in 1889.",
        answer="The Eiffel Tower is located in Paris. It was completed in 1889.",
    )
    res_ok = detector.detect(req_ok)
    assert res_ok.status == MethodStatus.COMPLETED
    assert res_ok.verdict == Verdict.SUPPORTED
    assert res_ok.support_score is not None and res_ok.support_score >= 0.9

    # Contradicted (wrong year) + Not Supported (unrelated fabricated fact)
    req_bad = DetectionRequest(
        question="When was the Eiffel Tower completed?",
        context="The Eiffel Tower is located in Paris. It was completed in 1889.",
        answer="The Eiffel Tower was completed in 1955. Penguins live inside its basement.",
    )
    res_bad = detector.detect(req_bad)
    assert res_bad.status == MethodStatus.COMPLETED
    assert len(res_bad.claims) == 2
    assert res_bad.claims[0].verdict == Verdict.CONTRADICTED
    assert res_bad.claims[1].verdict == Verdict.NOT_SUPPORTED
    assert res_bad.verdict == Verdict.CONTRADICTED

def test_factscore_is_not_ready_until_a_neural_verifier_is_loaded() -> None:
    cfg = AppConfig.load()
    cfg.set("detection.llm_judge.provider", "none")
    detector = FactScoreDetector(config=cfg, model_manager=ModelManager(cfg))
    result = detector.detect(
        DetectionRequest(
            question="When was the Eiffel Tower completed?",
            context="The Eiffel Tower was completed in 1889.",
            answer="The Eiffel Tower was completed in 1889.",
        )
    )
    assert result.status == MethodStatus.NOT_READY
    assert result.hallucination_score is None
    assert "NLI" in result.explanation or "verifier" in result.explanation.lower()
