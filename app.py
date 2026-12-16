"""Main Streamlit application entrypoint for HalluciGuard."""

from __future__ import annotations

import streamlit as st

from config.config import AppConfig
from src.data.dataset_manager import DatasetManager
from src.database.db_manager import DatabaseManager
from src.detection.engine import DetectionEngine
from src.models.model_manager import ModelManager
from src.ui.pages import (
    render_comparison_page,
    render_dashboard_page,
    render_dataset_page,
    render_detector_page,
    render_evaluation_page,
    render_history_page,
    render_model_page,
)
from src.ui.styles import APP_CSS

st.set_page_config(
    page_title="HalluciGuard | Phát hiện Hallucination",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_services() -> tuple[AppConfig, ModelManager, DetectionEngine, DatasetManager, DatabaseManager]:
    """Initialize and cache stateful system services in Streamlit session_state."""
    if "app_config" not in st.session_state:
        cfg = AppConfig.load()
        model_mgr = ModelManager(cfg)
        engine = DetectionEngine(config=cfg, model_manager=model_mgr)
        dataset_mgr = DatasetManager(config=cfg)
        db_mgr = DatabaseManager(db_path=cfg.db_path)

        st.session_state["app_config"] = cfg
        st.session_state["model_manager"] = model_mgr
        st.session_state["detection_engine"] = engine
        st.session_state["dataset_manager"] = dataset_mgr
        st.session_state["db_manager"] = db_mgr

    return (
        st.session_state["app_config"],
        st.session_state["model_manager"],
        st.session_state["detection_engine"],
        st.session_state["dataset_manager"],
        st.session_state["db_manager"],
    )


def main() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)
    config, model_mgr, engine, dataset_mgr, db_mgr = _get_services()

    with st.sidebar:
        st.header("HalluciGuard")
        st.caption("Phân tích bằng 5 phương pháp phát hiện Hallucination")
        page = st.radio(
            "Điều hướng",
            [
                "1. Tổng quan",
                "2. Phát hiện Hallucination",
                "3. So sánh phương pháp",
                "4. Quản lý dữ liệu",
                "5. Quản lý mô hình",
                "6. Đánh giá",
                "7. Lịch sử",
            ],
        )
        st.divider()
        st.caption(f"Thiết bị: `{model_mgr.resolve_device().upper()}`")
        model_records = model_mgr.list_models()
        loaded_count = sum(1 for model in model_records if model["status"] == "loaded")
        st.caption(f"Mô hình đã tải: `{loaded_count}/{len(model_records)}`")

    if page.startswith("1."):
        render_dashboard_page(db_mgr)
    elif page.startswith("2."):
        render_detector_page(engine, db_mgr)
    elif page.startswith("3."):
        render_comparison_page(db_mgr)
    elif page.startswith("4."):
        render_dataset_page(dataset_mgr)
    elif page.startswith("5."):
        render_model_page(config, model_mgr, engine)
    elif page.startswith("6."):
        render_evaluation_page(config, dataset_mgr, engine, db_mgr)
    elif page.startswith("7."):
        render_history_page(db_mgr)


if __name__ == "__main__":
    main()
