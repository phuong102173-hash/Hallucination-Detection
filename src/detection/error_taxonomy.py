"""Evidence-gated classification of hallucination error categories.

The classifier is deliberately conservative: it only emits a positive category
when the required source material is present and the supporting evidence can be
traced back to that material. Missing inputs are reported as uncertain.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional

from src.schemas import DetectionRequest, MethodResult, MethodStatus, Verdict


ERROR_TYPES = {
    "factual_error": "Factual Error",
    "unfaithful_summary": "Unfaithful Summary",
    "fabricated_citation": "Fabricated Citation",
}


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def _source_texts(request: DetectionRequest) -> List[str]:
    values: List[str] = []
    if request.context and request.context.strip():
        values.append(request.context)
    chunks = request.knowledge_chunks or []
    values.extend(str(item) for item in chunks if str(item).strip())
    metadata = request.metadata or {}
    for key in ("source_text", "summary_source", "original_text"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            values.append(value)
    return values


def _claim_evidence_is_grounded(claim: Any, source_texts: Iterable[str]) -> bool:
    sources = [_norm(item) for item in source_texts if _norm(item)]
    if not sources:
        return False
    for evidence in getattr(claim, "evidence", []) or []:
        quote = _norm(getattr(evidence, "text", ""))
        if quote and any(quote in source for source in sources):
            return True
    return False


def _completed_claims(results: Mapping[str, MethodResult]) -> List[Any]:
    claims: List[Any] = []
    for result in results.values():
        if result.status != MethodStatus.COMPLETED:
            continue
        claims.extend(result.claims or [])
    return claims


def _citation_ids(answer: str) -> List[str]:
    """Recognize common numeric bracket citations and explicit source tags."""
    found = re.findall(r"\[(\d{1,3})\]|\(\s*(?:source|ref)\s*:\s*([^\)]+)\)", answer or "", re.I)
    ids: List[str] = []
    for number, label in found:
        value = number or label.strip()
        if value and value not in ids:
            ids.append(value)
    return ids


def _citation_registry(metadata: Mapping[str, Any]) -> Optional[set[str]]:
    raw = metadata.get("citation_sources", metadata.get("references"))
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        return {str(key).strip() for key in raw if str(key).strip()}
    if isinstance(raw, list):
        ids = set()
        for index, item in enumerate(raw, start=1):
            if isinstance(item, Mapping):
                value = item.get("id", item.get("source_id", index))
            else:
                value = index
            ids.add(str(value).strip())
        return ids
    return None


def classify_error_types(
    request: DetectionRequest,
    method_results: Mapping[str, MethodResult],
) -> Dict[str, Any]:
    """Return conservative per-category outcomes for one detection request.

    Required optional metadata:
      task_type='summary' and source_text/summary_source for summary faithfulness;
      citation_sources (mapping or list) when validating answer citations.
    """
    metadata = request.metadata or {}
    claims = _completed_claims(method_results)
    source_texts = _source_texts(request)

    # A factual error requires an explicit contradiction plus evidence quoted
    # from the supplied context/source. Not Supported alone is not enough.
    factual_claims = [
        claim for claim in claims
        if claim.verdict == Verdict.CONTRADICTED
        and _claim_evidence_is_grounded(claim, source_texts)
    ]
    factual = {
        "status": "detected" if factual_claims else ("uncertain" if not source_texts else "not_detected"),
        "error_type": ERROR_TYPES["factual_error"],
        "claim_ids": sorted({int(c.claim_id) for c in factual_claims}),
        "reason": (
            "Có claim bị mâu thuẫn với bằng chứng trích được từ nguồn đầu vào."
            if factual_claims else
            "Chưa có bằng chứng mâu thuẫn được xác minh trực tiếp từ nguồn đầu vào."
        ),
    }

    task_type = str(metadata.get("task_type", "")).strip().casefold()
    summary_source_present = task_type in {"summary", "summarization", "tóm tắt"} and any(
        str(metadata.get(key, "")).strip()
        for key in ("source_text", "summary_source", "original_text")
    )
    summary_claims = factual_claims if summary_source_present else []
    summary = {
        "status": "detected" if summary_claims else ("not_applicable" if not summary_source_present else "not_detected"),
        "error_type": ERROR_TYPES["unfaithful_summary"],
        "claim_ids": sorted({int(c.claim_id) for c in summary_claims}),
        "reason": (
            "Có nội dung tóm tắt mâu thuẫn với văn bản nguồn."
            if summary_claims else
            "Chỉ đánh giá khi task_type là summary và có văn bản nguồn."
        ),
    }

    citation_ids = _citation_ids(request.answer)
    registry = _citation_registry(metadata)
    if not citation_ids:
        citation_status = "not_applicable"
        citation_reason = "Không phát hiện ký hiệu trích dẫn thuộc các định dạng đang hỗ trợ."
        fabricated: List[str] = []
    elif registry is None:
        citation_status = "uncertain"
        citation_reason = "Có trích dẫn nhưng chưa cung cấp danh mục nguồn để đối chiếu."
        fabricated = []
    else:
        fabricated = [item for item in citation_ids if item not in registry]
        citation_status = "detected" if fabricated else "not_detected"
        citation_reason = (
            "Có mã trích dẫn không tồn tại trong danh mục nguồn được cung cấp."
            if fabricated else
            "Các mã trích dẫn đều tồn tại trong danh mục nguồn được cung cấp."
        )
    citation = {
        "status": citation_status,
        "error_type": ERROR_TYPES["fabricated_citation"],
        "citation_ids": citation_ids,
        "unmatched_citation_ids": fabricated,
        "reason": citation_reason,
    }

    return {
        "version": "1.0",
        "policy": "evidence_gated",
        "categories": {
            "factual_error": factual,
            "unfaithful_summary": summary,
            "fabricated_citation": citation,
        },
        "notes": [
            "Not Supported không tự động được xem là Factual Error.",
            "Unfaithful Summary chỉ được xét khi có văn bản nguồn.",
            "Fabricated Citation chỉ được kết luận khi có danh mục nguồn để đối chiếu.",
        ],
    }
