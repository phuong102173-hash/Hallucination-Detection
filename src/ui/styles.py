"""UI styling, verdict badges, and Vietnamese display helpers for Streamlit."""

from __future__ import annotations

import html
from typing import Dict

from src.schemas import MethodStatus, Verdict

VERDICT_COLORS: Dict[str, tuple[str, str]] = {
    Verdict.SUPPORTED.value: ("#0f5132", "#d1e7dd"),
    Verdict.CONTRADICTED.value: ("#842029", "#f8d7da"),
    Verdict.NOT_SUPPORTED.value: ("#664d03", "#fff3cd"),
    Verdict.UNCERTAIN.value: ("#41464b", "#e2e3e5"),
}

VERDICT_LABELS_VI: Dict[str, str] = {
    Verdict.SUPPORTED.value: "Supported (Có bằng chứng hỗ trợ)",
    Verdict.CONTRADICTED.value: "Contradicted (Mâu thuẫn bằng chứng)",
    Verdict.NOT_SUPPORTED.value: "Not Supported (Thiếu bằng chứng)",
    Verdict.UNCERTAIN.value: "Uncertain (Chưa đủ thông tin)",
}

STATUS_LABELS_VI: Dict[str, str] = {
    MethodStatus.COMPLETED.value: "Hoàn tất",
    MethodStatus.NOT_READY.value: "Chưa sẵn sàng",
    MethodStatus.DISABLED.value: "Đã tắt",
    MethodStatus.ERROR.value: "Lỗi thực thi",
}

APP_CSS = """
<style>
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.hd-badge {
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.85rem;
}
.hd-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.8rem;
}
</style>
"""


def render_verdict_badge(verdict: Verdict | str) -> str:
    """Return safe HTML pill badge for a 4-way Verdict."""
    val = verdict.value if isinstance(verdict, Verdict) else str(verdict)
    fg, bg = VERDICT_COLORS.get(val, ("#41464b", "#e2e3e5"))
    label = html.escape(VERDICT_LABELS_VI.get(val, val))
    return f'<span class="hd-badge" style="color:{fg}; background:{bg};">{label}</span>'


def render_status_badge(status: MethodStatus | str) -> str:
    """Return safe HTML pill badge for MethodStatus."""
    val = status.value if isinstance(status, MethodStatus) else str(status)
    palette = {
        "completed": ("#0f5132", "#d1e7dd"),
        "not_ready": ("#664d03", "#fff3cd"),
        "disabled": ("#41464b", "#e2e3e5"),
        "error": ("#842029", "#f8d7da"),
    }
    fg, bg = palette.get(val, ("#41464b", "#e2e3e5"))
    label = html.escape(STATUS_LABELS_VI.get(val, val))
    return f'<span class="hd-badge" style="color:{fg}; background:{bg};">{label}</span>'
