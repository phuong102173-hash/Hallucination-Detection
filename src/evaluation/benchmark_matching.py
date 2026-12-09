"""Conservative reference matching helpers for benchmark answer labels.

These helpers intentionally return None when an answer cannot be matched safely;
ambiguous model outputs must not be silently labelled correct or incorrect.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

_WORD_RE = re.compile(r"[\w]+", re.UNICODE)
_NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?(?!\w)")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return " ".join(_WORD_RE.findall(text))


def _leading_yes_no(text: str) -> Optional[str]:
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip().casefold()
    normalized = re.sub(r"^(?:the\s+)?answer\s+is\s*[:,-]?\s*", "", normalized)
    normalized = re.sub(r"^(?:it\s+is\s+)?", "", normalized)
    match = re.match(r"^(yes|no)\b", normalized)
    return match.group(1) if match else None


def match_reference_answer(prediction: str, reference: str) -> Optional[bool]:
    """Return True/False only for clear matches; otherwise return None.

    Handles yes/no answers, single numeric answers, and unambiguous textual
    exact/phrase matches. It deliberately avoids fuzzy scoring that could turn
    a partially matching or ambiguous answer into a false benchmark label.
    """
    pred = str(prediction or "").strip()
    ref = str(reference or "").strip()
    if not pred or not ref:
        return None

    ref_norm = _normalize(ref)
    pred_norm = _normalize(pred)
    if not ref_norm or not pred_norm:
        return None

    if ref_norm in {"yes", "no"}:
        lead = _leading_yes_no(pred)
        if lead is not None:
            return lead == ref_norm
        # Accept an unambiguous yes/no token only when the opposite token is absent.
        tokens = set(_WORD_RE.findall(pred.casefold()))
        has_yes, has_no = "yes" in tokens, "no" in tokens
        if has_yes != has_no:
            # Negated forms such as "not yes" are not considered unambiguous.
            if re.search(r"\bnot\s+(?:the\s+)?" + ("yes" if has_yes else "no") + r"\b", pred.casefold()):
                return None
            return has_yes == (ref_norm == "yes")
        return None

    ref_numbers = _NUMBER_RE.findall(ref)
    if ref_numbers and len(ref_numbers) == 1 and ref_norm == _normalize(ref_numbers[0]):
        pred_numbers = _NUMBER_RE.findall(pred)
        if len(pred_numbers) == 1:
            return pred_numbers[0].replace(",", ".") == ref_numbers[0].replace(",", ".")
        if ref_numbers[0] in pred_numbers and len(set(pred_numbers)) == 1:
            return True
        if pred_numbers and len(set(pred_numbers)) == 1:
            return False
        return None

    if pred_norm == ref_norm:
        return True
    # Only accept a complete reference phrase, not token overlap.
    if f" {ref_norm} " in f" {pred_norm} ":
        return True
    return None
