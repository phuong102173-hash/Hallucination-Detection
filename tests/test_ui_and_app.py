"""Smoke & integration tests for all 7 Streamlit pages via streamlit.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.schemas import MethodStatus, Verdict
from src.ui.styles import render_status_badge, render_verdict_badge


def test_ui_badges() -> None:
    badge_html = render_verdict_badge(Verdict.CONTRADICTED)
    assert "Contradicted" in badge_html
    assert "hd-badge" in badge_html

    status_html = render_status_badge(MethodStatus.NOT_READY)
    assert "Chưa sẵn sàng" in status_html


def test_all_seven_streamlit_pages_render_without_exception() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Tổng quan Hệ thống (Dashboard)"

    expected_titles = {
        "2. Hallucination Detector": "Phát hiện Hallucination (Hallucination Detector)",
        "3. Method Comparison": "So sánh Phương pháp (Method Comparison)",
        "4. Dataset Management": "Quản lý Dữ liệu (Dataset Management)",
        "5. Model Management": "Quản lý Mô hình (Model Management)",
        "6. Evaluation": "Đánh giá Mô hình (Evaluation)",
        "7. History": "Lịch sử Phân tích (History)",
    }

    for option_label, expected_title in expected_titles.items():
        at.sidebar.radio[0].set_value(option_label).run()
        assert not at.exception, f"Exception on page {option_label}: {at.exception}"
        assert at.title[0].value == expected_title
