"""Atomic factual claim decomposition from LLM answers."""

from __future__ import annotations

import re
from typing import List

_ABBREV_PATTERN = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K)\.", re.IGNORECASE)
_DECIMAL_PATTERN = re.compile(r"(?<=\d)\.(?=\d)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_CONJUNCTION_SPLIT_RE = re.compile(
    r"\s*(?:;\s+|\s+(?:and|but|while|whereas|và|nhưng|đồng thời)\s+)",
    re.IGNORECASE,
)
_FILLER_ONLY_RE = re.compile(
    r"^(?:sure|certainly|of course|here is(?: the answer)?|okay|vâng|dưới đây là câu trả lời)[.!:,]*$",
    re.IGNORECASE,
)

# Verbs/auxiliaries suggesting a clause already has an explicit predicate without subject
_PREDICATE_START_RE = re.compile(
    r"^(?:is|are|was|were|has|have|had|can|could|will|would|did|does|won|born|founded|located|"
    r"served|worked|wrote|built|created|discovered|là|được|có|sinh|sống|làm|giành)\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> List[str]:
    """Split input text into clean sentences while protecting abbreviations and decimals."""
    if not text or not text.strip():
        return []

    protected = _DECIMAL_PATTERN.sub("<DOT>", text.strip())
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), protected)

    raw_parts = _SENTENCE_SPLIT_RE.split(protected)
    sentences: List[str] = []
    for part in raw_parts:
        restored = part.replace("<DOT>", ".").strip()
        restored = _BULLET_PREFIX_RE.sub("", restored).strip()
        if restored and not _FILLER_ONLY_RE.match(restored):
            sentences.append(restored)
    return sentences


def _extract_leading_subject(clause: str) -> str:
    """Heuristically recover the grammatical subject of the first clause."""
    tokens = clause.strip().split()
    if len(tokens) < 2:
        return ""
    verb_markers = {
        "is", "are", "was", "were", "has", "have", "had", "can", "could",
        "will", "would", "did", "does", "won", "born", "founded", "located",
        "served", "worked", "wrote", "built", "created", "discovered",
        "là", "được", "có", "sinh", "sống", "làm", "giành",
    }
    subject_tokens: List[str] = []
    for tok in tokens[:6]:
        if tok.lower().strip(",;:") in verb_markers:
            break
        subject_tokens.append(tok)
    if not subject_tokens or len(subject_tokens) == len(tokens[:6]):
        return ""
    return " ".join(subject_tokens).strip(" ,;:")


class ClaimExtractor:
    """Decomposes an LLM response into atomic factual claims."""

    def __init__(self, min_claim_words: int = 3) -> None:
        self.min_claim_words = min_claim_words

    def extract_claims(self, answer: str) -> List[str]:
        """Extract deduplicated atomic claims from an answer string."""
        sentences = split_sentences(answer)
        atomic_claims: List[str] = []
        seen: set[str] = set()

        for sentence in sentences:
            clauses = self._decompose_sentence(sentence)
            for clause in clauses:
                cleaned = clause.strip().rstrip(";,").strip()
                if not cleaned:
                    continue
                if cleaned[-1] not in ".!?":
                    cleaned = f"{cleaned}."
                word_count = len(cleaned.split())
                if word_count < self.min_claim_words:
                    continue
                norm_key = cleaned.lower()
                if norm_key not in seen:
                    seen.add(norm_key)
                    atomic_claims.append(cleaned)

        if not atomic_claims and answer.strip():
            fallback = answer.strip()
            if fallback[-1] not in ".!?":
                fallback += "."
            atomic_claims.append(fallback)
        return atomic_claims

    def _decompose_sentence(self, sentence: str) -> List[str]:
        parts = [p.strip() for p in _CONJUNCTION_SPLIT_RE.split(sentence) if p.strip()]
        if len(parts) <= 1:
            return [sentence]

        lead_subject = _extract_leading_subject(parts[0])
        claims: List[str] = [parts[0]]
        for clause in parts[1:]:
            if lead_subject and _PREDICATE_START_RE.match(clause):
                claims.append(f"{lead_subject} {clause}")
            else:
                claims.append(clause)
        return claims
