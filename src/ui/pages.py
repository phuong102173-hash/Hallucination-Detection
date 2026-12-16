"""All 7 Streamlit page renderers for the Hallucination Detection System."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from config.config import AppConfig
from src.data.dataset_manager import DatasetManager
from src.database.db_manager import DatabaseManager
from src.detection.engine import METHOD_ORDER, DetectionEngine
from src.evaluation.metrics import EvaluationEngine, EvaluationMetrics
from src.models.model_manager import ModelManager
from src.schemas import DetectionReport, DetectionRequest, MethodResult, MethodStatus, Verdict
from src.ui.charts import (
    render_confusion_matrix_chart,
    render_evaluation_comparison_bar,
    render_method_scores_bar,
    render_verdict_pie,
)
from src.ui.styles import render_status_badge, render_verdict_badge


def render_dashboard_page(db: DatabaseManager) -> None:
    st.title("Tổng quan Hệ thống (Dashboard)")
    st.caption("Theo dõi tổng số lượt phân tích, atomic claims và hiệu suất các phương pháp phát hiện Hallucination.")

    stats = db.get_dashboard_stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng lượt phân tích", stats["total_analyses"])
    c2.metric("Tổng Factual Claims", stats["total_claims"])
    c3.metric("Tỷ lệ Hallucination", f"{stats['hallucination_rate'] * 100:.1f}%")
    c4.metric("Tỷ lệ Supported", f"{stats['supported_rate'] * 100:.1f}%")

    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        render_verdict_pie(st, stats["verdict_counts"], "Phân bố Verdict (Answer-level)")
    with col_right:
        method_rows = stats["method_stats"]
        render_method_scores_bar(
            st,
            method_rows,
            x_col="display_name",
            y_col="avg_hallucination_score",
            title="Điểm Hallucination trung bình theo phương pháp",
        )

    if stats["method_stats"]:
        st.subheader("Thống kê chi tiết theo phương pháp")
        df = pd.DataFrame(stats["method_stats"])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Chưa có lượt phân tích nào được lưu. Hãy thử chạy ở trang **Hallucination Detector**.")


def render_detector_page(
    engine: DetectionEngine,
    db: DatabaseManager,
) -> None:
    st.title("Phát hiện Hallucination (Hallucination Detector)")
    st.caption("Nhập câu hỏi, ngữ cảnh và câu trả lời của LLM để phân tích theo 4 nhãn: Supported, Contradicted, Not Supported, Uncertain.")

    presets = {
        "Tự nhập": ("", "", "", ""),
        "Ví dụ 1: Hỗ trợ đúng sự thật (Supported)": (
            "Marie Curie won Nobel Prizes in which fields?",
            "Marie Curie was a Polish and naturalized-French physicist and chemist. She won the Nobel Prize in Physics in 1903 and the Nobel Prize in Chemistry in 1911.",
            "Marie Curie won the Nobel Prize in Physics in 1903. She also won the Nobel Prize in Chemistry in 1911.",
            "Marie Curie won the Nobel Prize in Physics in 1903 and Chemistry in 1911.\nShe received two Nobel Prizes, in Physics (1903) and Chemistry (1911).",
        ),
        "Ví dụ 2: Mâu thuẫn & Thiếu bằng chứng (Contradicted + Not Supported)": (
            "When was the Eiffel Tower completed and who designed it?",
            "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. Constructed from 1887 to 1889, it was named after engineer Gustave Eiffel.",
            "The Eiffel Tower was completed in 1920 and was designed by Leonardo da Vinci. It also houses a submarine museum in its basement.",
            "The Eiffel Tower was built between 1887 and 1889 in Paris.\nGustave Eiffel's company designed and built the Eiffel Tower in 1889.",
        ),
    }

    selected_preset = st.selectbox("Chọn mẫu minh họa nhanh (tùy chọn):", list(presets.keys()))
    p_q, p_c, p_a, p_s = presets[selected_preset]

    with st.form("detector_form"):
        question = st.text_area("Câu hỏi (Question)", value=p_q, height=80)
        context = st.text_area("Ngữ cảnh / Bằng chứng nguồn (Context)", value=p_c, height=130)
        answer = st.text_area("Câu trả lời của LLM (LLM Answer)", value=p_a, height=120)
        raw_samples = st.text_area(
            "Các mẫu trả lời độc lập cho SelfCheckGPT (mỗi dòng 1 mẫu, tùy chọn nếu chưa cấu hình LLM API)",
            value=p_s,
            height=90,
        )

        st.markdown("**Chọn phương pháp phát hiện:**")
        readiness_map = engine.check_all_readiness()
        cols = st.columns(5)
        selected_methods: List[str] = []
        for idx, m_name in enumerate(METHOD_ORDER):
            det = engine.detectors[m_name]
            r_status = readiness_map[m_name]
            badge_hint = "Sẵn sàng" if r_status.is_ready else "Chưa tải model"
            checked = cols[idx].checkbox(
                f"{det.display_name}\n({badge_hint})",
                value=engine.is_method_enabled(m_name),
                key=f"chk_{m_name}",
            )
            if checked:
                selected_methods.append(m_name)

        save_to_db = st.checkbox("Lưu kết quả vào lịch sử SQLite", value=True)
        submitted = st.form_submit_button("Chạy phân tích Hallucination", type="primary")

    if submitted:
        if not answer.strip() or (not question.strip() and not context.strip()):
            st.error("Vui lòng nhập Câu trả lời và ít nhất Câu hỏi hoặc Ngữ cảnh.")
            return
        if not selected_methods:
            st.warning("Hãy chọn ít nhất một phương pháp phát hiện.")
            return

        samples = [line.strip() for line in raw_samples.splitlines() if line.strip()]
        req = DetectionRequest(
            question=question.strip(),
            context=context.strip(),
            answer=answer.strip(),
            reference_samples=samples or None,
        )
        with st.spinner("Đang phân tích claims và kiểm chứng bằng chứng..."):
            report = engine.run(req, methods=selected_methods)
            st.session_state["latest_report"] = report
            if save_to_db:
                db.save_report(report)

    report: DetectionReport | None = st.session_state.get("latest_report")
    if report is not None:
        st.divider()
        st.subheader("Kết quả tổng hợp (Consensus)")
        m1, m2, m3 = st.columns([2, 1, 1])
        m1.markdown(f"**Verdict tổng hợp:** {render_verdict_badge(report.consensus_verdict)}", unsafe_allow_html=True)
        score_txt = (
            f"{report.consensus_hallucination_score:.4f}"
            if report.consensus_hallucination_score is not None
            else "N/A"
        )
        m2.metric("Điểm Hallucination", score_txt)
        m3.metric("Số Atomic Claims", report.total_claims)

        st.subheader("Chi tiết theo từng phương pháp")
        for m_name, res in report.method_results.items():
            backend_tag = ""
            if res.metadata.get("is_fallback"):
                backend_tag = " | Chế độ fallback gần đúng"
            elif res.metadata.get("verifier_backend") or res.metadata.get("similarity_backend"):
                b_name = res.metadata.get("verifier_backend") or res.metadata.get("similarity_backend")
                backend_tag = f" | Backend: {b_name}"
            with st.expander(
                f"{res.display_name} — Trạng thái: {res.status.value}{backend_tag}",
                expanded=(res.status == MethodStatus.COMPLETED),
            ):
                st.markdown(
                    f"{render_status_badge(res.status)} &nbsp; {render_verdict_badge(res.verdict)}",
                    unsafe_allow_html=True,
                )
                if res.metadata.get("is_fallback"):
                    st.caption("⚠️ Đang chạy ở chế độ fallback gần đúng (chưa dùng mô hình neural đầy đủ).")
                c_a, c_b, c_c = st.columns(3)
                c_a.metric(
                    "Hallucination Score",
                    f"{res.hallucination_score:.4f}" if res.hallucination_score is not None else "Chưa có (Not Ready)",
                )
                c_b.metric(
                    "Support Score",
                    f"{res.support_score:.4f}" if res.support_score is not None else "Chưa có",
                )
                c_c.metric("Độ trễ (ms)", f"{res.latency_ms:.1f}")

                st.write(f"**Giải thích:** {res.explanation}")
                if res.error_message:
                    st.warning(f"Chi tiết trạng thái: {res.error_message}")

                if res.claims:
                    st.markdown("**Phân tích từng Factual Claim:**")
                    claim_rows = [
                        {
                            "#": c.claim_id,
                            "Claim": c.claim_text,
                            "Verdict": c.verdict.value,
                            "Hallucination": c.hallucination_score,
                            "Support": c.support_score,
                            "Evidence": c.evidence[0].text[:160] if c.evidence else "",
                            "Reasoning": c.reasoning,
                        }
                        for c in res.claims
                    ]
                    st.dataframe(pd.DataFrame(claim_rows), use_container_width=True, hide_index=True)


def render_comparison_page(db: DatabaseManager) -> None:
    st.title("So sánh Phương pháp (Method Comparison)")
    st.caption("Đối chiếu điểm Hallucination, Verdict, độ trễ và sự bất đồng giữa 5 phương pháp.")

    report: DetectionReport | None = st.session_state.get("latest_report")
    analyses = db.list_analyses(limit=30)

    source_choice = None
    if analyses:
        options = {
            f"{a['created_at'][:19]} | {a['consensus_verdict']} | {a['question'][:50]}": a["id"]
            for a in analyses
        }
        if report is not None:
            label = f"[Phiên hiện tại] {report.question[:50]}"
            choice = st.selectbox("Chọn phiên phân tích để so sánh:", [label] + list(options.keys()))
            if choice != label:
                source_choice = options[choice]
        else:
            choice = st.selectbox("Chọn phiên phân tích từ lịch sử:", list(options.keys()))
            source_choice = options[choice]

    rows: List[Dict[str, Any]] = []
    if source_choice is not None:
        detail = db.get_analysis_detail(source_choice)
        if detail:
            st.info(f"**Câu hỏi:** {detail['analysis']['question']}\n\n**Câu trả lời:** {detail['analysis']['answer']}")
            for m in detail["methods"]:
                rows.append(
                    {
                        "method_name": m["method_name"],
                        "display_name": m["display_name"],
                        "status": m["status"],
                        "verdict": m["verdict"],
                        "hallucination_score": m["hallucination_score"],
                        "support_score": m["support_score"],
                        "latency_ms": m["latency_ms"],
                        "explanation": m["explanation"],
                    }
                )
    elif report is not None:
        st.info(f"**Câu hỏi:** {report.question}\n\n**Câu trả lời:** {report.answer}")
        for m_name, res in report.method_results.items():
            rows.append(
                {
                    "method_name": m_name,
                    "display_name": res.display_name,
                    "status": res.status.value,
                    "verdict": res.verdict.value,
                    "hallucination_score": res.hallucination_score,
                    "support_score": res.support_score,
                    "latency_ms": round(res.latency_ms, 2),
                    "explanation": res.explanation,
                }
            )

    if not rows:
        st.warning("Chưa có dữ liệu so sánh. Hãy chạy phân tích ở trang **Hallucination Detector**.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        render_method_scores_bar(
            st,
            rows,
            x_col="display_name",
            y_col="hallucination_score",
            title="So sánh Hallucination Score (cao hơn = dễ hallucinate hơn)",
        )
    with col2:
        render_method_scores_bar(
            st,
            rows,
            x_col="display_name",
            y_col="support_score",
            title="So sánh Support Score (cao hơn = đáng tin hơn)",
        )

    completed_rows = [r for r in rows if r["status"] == MethodStatus.COMPLETED.value]
    not_ready_rows = [r for r in rows if r["status"] != MethodStatus.COMPLETED.value]

    st.subheader("Phân tích sự khác biệt giữa các phương pháp")
    if completed_rows:
        verdicts = {r["verdict"] for r in completed_rows}
        if len(verdicts) == 1:
            st.success(f"Các phương pháp đã hoàn tất ({len(completed_rows)}) đồng thuận hoàn toàn ở nhãn: **{next(iter(verdicts))}**.")
        else:
            diff_summary = ", ".join(
                f"{r['display_name']}={r['verdict']}" for r in completed_rows
            )
            st.warning(f"Có sự khác biệt giữa các phương pháp hoàn tất: {diff_summary}.")
    if not_ready_rows:
        st.info(
            "Các phương pháp chưa sẵn sàng / chưa chạy: "
            + ", ".join(f"{r['display_name']} ({r['status']})" for r in not_ready_rows)
        )


def render_dataset_page(dataset_mgr: DatasetManager) -> None:
    st.title("Quản lý Dữ liệu (Dataset Management)")
    st.caption("Import, chuẩn hóa schema, kiểm tra dữ liệu thiếu/trùng lặp và chia train/validation/test cho HaluEval, TruthfulQA, HallusionBench hoặc custom CSV/JSON/JSONL.")

    with st.expander("Import & Chuẩn hóa Dataset mới", expanded=True):
        uploaded = st.file_uploader("Tải lên tệp CSV, JSON hoặc JSONL", type=["csv", "json", "jsonl"])
        c1, c2 = st.columns(2)
        dataset_type = c1.selectbox("Định dạng nguồn", ["halueval", "truthfulqa", "hallusionbench", "custom"])
        output_name = c2.text_input("Tên tệp đầu ra (trong data/processed/)", value="normalized_dataset.jsonl")

        s1, s2, s3 = st.columns(3)
        train_r = s1.number_input("Tỷ lệ Train", min_value=0.1, max_value=0.9, value=0.7, step=0.05)
        val_r = s2.number_input("Tỷ lệ Validation", min_value=0.0, max_value=0.5, value=0.15, step=0.05)
        test_r = s3.number_input("Tỷ lệ Test", min_value=0.05, max_value=0.5, value=0.15, step=0.05)

        dedup = st.checkbox("Loại bỏ mẫu trùng lặp", value=True)
        drop_missing_ctx = st.checkbox("Loại bỏ mẫu thiếu Context", value=False)

        if st.button("Import và Chuẩn hóa", type="primary"):
            if uploaded is None:
                st.error("Vui lòng chọn tệp để tải lên.")
            elif abs(train_r + val_r + test_r - 1.0) > 1e-3:
                st.error("Tổng tỷ lệ Train + Validation + Test phải bằng 1.0.")
            else:
                suffix = Path(uploaded.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.getbuffer())
                    tmp_path = Path(tmp.name)
                try:
                    samples, report, dest = dataset_mgr.import_and_normalize(
                        file_path=tmp_path,
                        dataset_type=dataset_type,
                        output_name=output_name,
                        split_ratios=(float(train_r), float(val_r), float(test_r)),
                        drop_missing_context=drop_missing_ctx,
                        deduplicate=dedup,
                    )
                    st.success(f"Đã chuẩn hóa {len(samples)} mẫu và lưu tại `{dest}`.")
                    st.json(
                        {
                            "total_input": report.total_input,
                            "valid_count": report.valid_count,
                            "missing_removed": report.missing_removed,
                            "duplicates_removed": report.duplicates_removed,
                            "label_distribution": report.label_distribution,
                            "split_distribution": report.split_distribution,
                            "issues": report.issues,
                        }
                    )
                except Exception as exc:
                    st.error(f"Lỗi xử lý dataset: {exc}")
                finally:
                    tmp_path.unlink(missing_ok=True)

    st.divider()
    st.subheader("Danh sách Dataset đã chuẩn hóa (`data/processed/`)")
    datasets = dataset_mgr.list_processed_datasets()
    if not datasets:
        st.info("Chưa có dataset nào trong `data/processed/`. Hãy import tệp dữ liệu hoặc chạy `scripts/download_datasets.py` / Kaggle Notebook 01.")
        return

    st.dataframe(pd.DataFrame(datasets), use_container_width=True, hide_index=True)

    selected_ds = st.selectbox("Xem chi tiết dataset:", [d["name"] for d in datasets])
    split_choice = st.selectbox(
        "Lọc theo Split:",
        ["all", "train", "val", "test", "validation", "image", "non_image", "unassigned"],
    )
    samples = dataset_mgr.load_processed(selected_ds, split=split_choice, limit=200)
    stats = dataset_mgr.get_statistics(samples)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Số mẫu hiển thị", stats["total"])
    k2.metric("Số Group", stats["total_groups"])
    k3.metric("Group trùng giữa Split", stats["group_overlap_count"])
    k4.metric("Mẫu Pending (chưa có dự đoán)", stats["pending_count"])
    k5.metric("Mẫu có Ảnh (Image)", stats["image_count"])
    st.caption(f"Phân bố nhãn: {stats['label_counts']} | Phân bố split: {stats['split_counts']}")

    if samples:
        st.dataframe(dataset_mgr.to_dataframe(samples), use_container_width=True, hide_index=True)


def render_model_page(config: AppConfig, model_mgr: ModelManager, engine: DetectionEngine) -> None:
    st.title("Quản lý Mô hình (Model Management)")
    st.caption("Kiểm tra trạng thái tải model, đường dẫn checkpoint/LoRA, chuyển đổi CPU/GPU và cấu hình LLM Provider.")

    caps = model_mgr.system_capabilities()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PyTorch", caps["torch_version"])
    c2.metric("CUDA khả dụng", "Có" if caps["cuda_available"] else "Không (CPU)")
    c3.metric("Active Device", caps["active_device"].upper())
    c4.metric("Transformers", "Đã cài" if caps["transformers_installed"] else "Chưa cài")

    st.subheader("Cấu hình Thiết bị & Tùy chọn Tải")
    d_col1, d_col2 = st.columns(2)
    chosen_dev = d_col1.selectbox(
        "Thiết bị ưu tiên (CPU / GPU)",
        ["auto", "cpu", "cuda"],
        index=["auto", "cpu", "cuda"].index(config.device_preference if config.device_preference in {"auto", "cpu", "cuda"} else "auto"),
    )
    local_only = d_col2.checkbox(
        "Chỉ tải từ cache cục bộ (HF_LOCAL_FILES_ONLY)",
        value=bool(config.get("models.local_files_only", True)),
    )
    if st.button("Áp dụng cấu hình thiết bị"):
        resolved = model_mgr.set_device_preference(chosen_dev)
        config.set("models.local_files_only", local_only)
        st.success(f"Đã cập nhật thiết bị hoạt động: {resolved}")

    st.subheader("Cấu hình LLM Provider (LLM-as-a-Judge & SelfCheckGPT)")
    current_provider = str(config.get("detection.llm_judge.provider", "none"))
    p_col1, p_col2, p_col3 = st.columns(3)
    provider_choice = p_col1.selectbox(
        "Provider",
        ["none", "local_hf", "openai_compatible"],
        index=["none", "local_hf", "openai_compatible"].index(
            current_provider if current_provider in {"none", "local_hf", "openai_compatible"} else "none"
        ),
    )
    api_base = p_col2.text_input("API Base URL", value=str(config.get("detection.llm_judge.api_base", "")))
    api_model = p_col3.text_input("API Model Name", value=str(config.get("detection.llm_judge.api_model", "Qwen/Qwen2.5-7B-Instruct")))
    if st.button("Lưu cấu hình Provider"):
        config.set("detection.llm_judge.provider", provider_choice)
        config.set("detection.llm_judge.api_base", api_base.strip())
        config.set("detection.llm_judge.api_model", api_model.strip())
        st.success(f"Đã cập nhật LLM Provider = {provider_choice}")

    st.divider()
    st.subheader("Danh sách Mô hình & Trạng thái")
    for rec_dict in model_mgr.list_models():
        key = rec_dict["key"]
        with st.expander(f"{rec_dict['display_name']} — Trạng thái: {rec_dict['status']}", expanded=True):
            st.write(
                f"**Model ID:** `{rec_dict['model_id']}` | "
                f"**Local Path:** `{rec_dict['local_path']}` | "
                f"**File cục bộ:** {'Có' if rec_dict['has_local_files'] else 'Chưa có'}"
            )
            if rec_dict["last_error"]:
                st.warning(f"Thông báo gần nhất: {rec_dict['last_error']}")

            new_id = st.text_input("Model ID", value=rec_dict["model_id"], key=f"id_{key}")
            new_local = st.text_input("Local Path", value=rec_dict["local_path"], key=f"loc_{key}")
            new_lora = ""
            if key == "qwen_judge":
                new_lora = st.text_input(
                    "Đường dẫn LoRA Adapter (tùy chọn sau khi fine-tune trên Kaggle)",
                    value=rec_dict["lora_adapter_path"],
                    key=f"lora_{key}",
                )

            b1, b2, b3 = st.columns(3)
            if b1.button("Cập nhật đường dẫn", key=f"upd_{key}"):
                model_mgr.update_model_config(
                    key,
                    model_id=new_id,
                    local_path=new_local,
                    lora_adapter_path=new_lora if key == "qwen_judge" else None,
                )
                st.success(f"Đã cập nhật cấu hình cho {key}.")

            if b2.button("Tải mô hình", key=f"load_{key}"):
                with st.spinner(f"Đang tải {key}..."):
                    updated = model_mgr.load_model(key, local_files_only=local_only)
                    if updated.status == "loaded":
                        st.success(f"Đã tải {key} thành công trên {updated.device}.")
                    else:
                        st.error(f"Không thể tải {key}: {updated.last_error}")

            if b3.button("Giải phóng bộ nhớ", key=f"unload_{key}"):
                model_mgr.unload_model(key)
                st.info(f"Đã unload {key}.")

    st.subheader("Kiểm tra Readiness của 5 phương pháp")
    readiness_rows = [
        {
            "method_name": r.method_name,
            "is_ready": r.is_ready,
            "device": r.device,
            "model_id": r.model_id,
            "reason": r.reason,
        }
        for r in engine.check_all_readiness().values()
    ]
    st.dataframe(pd.DataFrame(readiness_rows), use_container_width=True, hide_index=True)


def render_evaluation_page(
    config: AppConfig,
    dataset_mgr: DatasetManager,
    engine: DetectionEngine,
    db: DatabaseManager,
) -> None:
    st.title("Đánh giá Mô hình (Evaluation)")
    st.caption("Tính Precision, Recall, F1-score, Accuracy, Confusion Matrix và ROC-AUC ở cấp Answer-level và Claim-level.")

    with st.expander("Quy tắc ánh xạ nhãn & ngưỡng phân loại", expanded=False):
        st.markdown(
            """
            - **Positive Class (1 = Hallucinated):** `Contradicted`, `Not Supported` (hoặc `hallucination_score >= threshold`).
            - **Negative Class (0 = Factual):** `Supported` (hoặc `hallucination_score < threshold`).
            - **Uncertain:** Không bị gán nhãn sai; nếu không có `hallucination_score`, mẫu `Uncertain` được loại khỏi phép tính nhị phân và ghi rõ vào `skipped_samples`.
            """
        )

    c1, c2, c3 = st.columns(3)
    threshold = c1.slider("Ngưỡng phân loại (Threshold)", min_value=0.1, max_value=0.9, value=float(config.get("evaluation.default_threshold", 0.5)), step=0.05)
    eval_level = c2.selectbox("Cấp độ đánh giá", ["answer_level", "claim_level"])
    run_name = c3.text_input("Tên phiên đánh giá", value="eval_run")

    eval_engine = EvaluationEngine(threshold=threshold)

    tab_ds, tab_kaggle = st.tabs(["Chạy đánh giá trên Dataset cục bộ", "Import kết quả dự đoán từ Kaggle (JSON/JSONL)"])

    with tab_ds:
        datasets = dataset_mgr.list_processed_datasets()
        if not datasets:
            st.info("Chưa có dataset trong `data/processed/`. Hãy import dataset trước hoặc dùng tab **Import kết quả từ Kaggle**.")
        else:
            ds_name = st.selectbox("Chọn dataset:", [d["name"] for d in datasets])
            split_sel = st.selectbox("Chọn split:", ["test", "validation", "val", "train", "non_image", "image", "all"])
            max_samples = st.number_input("Số mẫu tối đa để chạy", min_value=1, max_value=500, value=25)
            chosen_methods = st.multiselect("Phương pháp đánh giá:", METHOD_ORDER, default=["factscore"])

            if st.button("Chạy Evaluation trên Dataset", type="primary"):
                samples = dataset_mgr.load_processed(ds_name, split=split_sel, limit=int(max_samples))
                if not samples:
                    st.warning("Dataset hoặc split đã chọn không có mẫu nào.")
                else:
                    preds_by_method: Dict[str, List[MethodResult]] = {m: [] for m in chosen_methods}
                    progress = st.progress(0.0)
                    for idx, s in enumerate(samples):
                        if s.prediction_status == "pending" or not s.answer.strip():
                            for m in chosen_methods:
                                preds_by_method[m].append(
                                    MethodResult(
                                        method_name=m,
                                        display_name=m,
                                        status=MethodStatus.NOT_READY,
                                        verdict=Verdict.UNCERTAIN,
                                        hallucination_score=None,
                                        support_score=None,
                                        explanation="Mẫu đang ở trạng thái pending (chưa có model_prediction).",
                                    )
                                )
                        else:
                            req = DetectionRequest(question=s.question, context=s.context, answer=s.answer)
                            report = engine.run(req, methods=chosen_methods)
                            for m in chosen_methods:
                                preds_by_method[m].append(report.method_results[m])
                        progress.progress((idx + 1) / len(samples))

                    if eval_level == "claim_level":
                        metrics_list = [
                            eval_engine.evaluate_claim_level_from_samples(m, samples, preds_by_method[m])
                            for m in chosen_methods
                        ]
                    else:
                        metrics_list = eval_engine.compare_methods(samples, preds_by_method)

                    st.session_state["latest_eval_metrics"] = metrics_list
                    for met in metrics_list:
                        db.save_evaluation_run(run_name, ds_name, eval_level, met.method_name, met.to_dict())

    with tab_kaggle:
        st.markdown(
            "Tải lên **kaggle_predictions.jsonl** để tính lại chỉ số theo từng benchmark/phương pháp, "
            "hoặc **kaggle_eval_summary.json / .csv** để xem báo cáo đã tính trên Kaggle."
        )
        pred_file = st.file_uploader(
            "Tệp kết quả từ Kaggle",
            type=["json", "jsonl", "csv"],
            key="kaggle_eval_upload",
        )

        if pred_file is not None and st.button("Import kết quả Kaggle", type="primary"):
            try:
                suffix = Path(pred_file.name).suffix.lower()
                if suffix == ".csv":
                    pred_df = pd.read_csv(pred_file)\n                    raw_records = pred_df.astype(object).where(pd.notna(pred_df), None).to_dict("records")
                elif suffix == ".jsonl":
                    raw_text = pred_file.getvalue().decode("utf-8")
                    raw_records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
                else:
                    payload = json.loads(pred_file.getvalue().decode("utf-8"))
                    if isinstance(payload, dict):
                        raw_records = payload.get("results", payload.get("predictions", [payload]))
                    else:
                        raw_records = payload

                if not isinstance(raw_records, list) or not raw_records:
                    raise ValueError("Tệp không chứa danh sách bản ghi hợp lệ.")

                # Notebook 04's kaggle_eval_summary contains metrics already computed on Kaggle.
                is_summary = all(
                    isinstance(row, dict)
                    and "method_name" in row
                    and "evaluation_status" in row
                    and "f1_score" in row
                    and "y_true" not in row
                    for row in raw_records
                )

                imported_metrics: List[EvaluationMetrics] = []
                if is_summary:
                    import math

                    for row in raw_records:
                        values = dict(row)
                        for key in ("methods_included", "positive_verdicts", "skip_reasons", "confusion_matrix"):
                            value = values.get(key)
                            if isinstance(value, str) and value.strip():
                                try:
                                    values[key] = json.loads(value)
                                except json.JSONDecodeError:
                                    pass
                        notes = values.get("notes", [])
                        values["notes"] = (
                            [part.strip() for part in notes.split(";") if part.strip()]
                            if isinstance(notes, str)
                            else (notes or [])
                        )
                        for key, value in list(values.items()):
                            if isinstance(value, float) and math.isnan(value):
                                values[key] = None
                        allowed = EvaluationMetrics.__dataclass_fields__.keys()
                        values = {key: value for key, value in values.items() if key in allowed}
                        imported_metrics.append(EvaluationMetrics(**values))

                    st.session_state["latest_eval_metrics"] = imported_metrics
                    for metric in imported_metrics:
                        db.save_evaluation_run(
                            run_name,
                            f"{pred_file.name}:{metric.benchmark or 'benchmark'}",
                            metric.level,
                            metric.method_name,
                            metric.to_dict(),
                        )
                    st.success(f"Đã nhập {len(imported_metrics)} dòng metric từ báo cáo Kaggle.")

                else:
                    # Notebook 04 exports one row per sample, benchmark and method.
                    # Keep benchmarks separate and count skipped/error rows in the denominator.
                    grouped: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
                    for row in raw_records:
                        if not isinstance(row, dict) or "method_name" not in row:
                            continue
                        benchmark = str(row.get("benchmark") or "kaggle_import")
                        method_name = str(row.get("method_name") or "unknown")
                        grouped.setdefault((benchmark, method_name), []).append(row)

                    if not grouped:
                        raise ValueError("Không tìm thấy các trường method_name trong tệp dự đoán.")

                    for (benchmark, method_name), items in sorted(grouped.items()):
                        y_true: List[int] = []
                        y_pred: List[int] = []
                        y_scores: List[float] = []
                        all_have_scores = True
                        skip_reasons: Dict[str, int] = {}

                        def bump(reason: str) -> None:
                            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

                        for item in items:
                            status = str(item.get("status") or "completed").lower()
                            if status != "completed":
                                bump(f"prediction_{status}")
                                continue

                            raw_true = item.get("y_true")
                            try:
                                if raw_true is None or pd.isna(raw_true) or int(raw_true) not in (0, 1):
                                    bump("missing_ground_truth")
                                    continue
                                true_value = int(raw_true)
                            except (TypeError, ValueError):
                                bump("invalid_ground_truth")
                                continue

                            score_value = item.get("hallucination_score")
                            score = None
                            try:
                                if score_value is not None and not pd.isna(score_value):
                                    score = float(score_value)
                                    if not 0.0 <= score <= 1.0:
                                        score = None
                            except (TypeError, ValueError):
                                score = None

                            if score is not None:
                                predicted_value = 1 if score >= threshold else 0
                                y_scores.append(score)
                            else:
                                verdict = str(item.get("verdict") or "").strip()
                                if verdict == Verdict.SUPPORTED.value:
                                    predicted_value = 0
                                elif verdict in {Verdict.CONTRADICTED.value, Verdict.NOT_SUPPORTED.value}:
                                    predicted_value = 1
                                else:
                                    bump("missing_score_or_uncertain_verdict")
                                    all_have_scores = False
                                    continue
                                all_have_scores = False

                            y_true.append(true_value)
                            y_pred.append(predicted_value)

                        metric = eval_engine.compute_binary_metrics(
                            method_name=method_name,
                            level=eval_level,
                            y_true=y_true,
                            y_pred=y_pred,
                            y_scores=y_scores if all_have_scores and len(y_scores) == len(y_true) else None,
                            total_samples=len(items),
                            skip_reasons=skip_reasons,
                        )
                        metric.benchmark = benchmark
                        metric.comparison_scope = "all_available"
                        metric.methods_included = [method_name]
                        imported_metrics.append(metric)
                        db.save_evaluation_run(
                            run_name,
                            f"{pred_file.name}:{benchmark}",
                            eval_level,
                            method_name,
                            metric.to_dict(),
                        )

                    st.session_state["latest_eval_metrics"] = imported_metrics
                    st.success(
                        f"Đã nhập kết quả cho {len(imported_metrics)} nhóm benchmark/phương pháp. "
                        "Các mẫu pending, lỗi hoặc thiếu nhãn được thống kê là skipped."
                    )

            except Exception as exc:
                st.error(f"Không thể nhập kết quả Kaggle: {exc}")

    metrics_list: List[EvaluationMetrics] | None = st.session_state.get("latest_eval_metrics")
    if metrics_list:
        st.divider()
        st.subheader("Kết quả đánh giá")
        eval_df = pd.DataFrame([m.to_dict() for m in metrics_list])
        st.dataframe(
            eval_df[
                [
                    "method_name",
                    "level",
                    "evaluation_status",
                    "total_samples",
                    "evaluated_samples",
                    "skipped_samples",
                    "precision",
                    "recall",
                    "f1_score",
                    "accuracy",
                    "roc_auc",
                    "skip_reasons",
                    "notes",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        render_evaluation_comparison_bar(st, eval_df)

        cm_cols = st.columns(min(3, len(metrics_list)))
        for idx, met in enumerate(metrics_list):
            if met.confusion_matrix:
                with cm_cols[idx % len(cm_cols)]:
                    render_confusion_matrix_chart(st, met.confusion_matrix, met.method_name)

        ex1, ex2 = st.columns(2)
        csv_data = eval_df.to_csv(index=False).encode("utf-8-sig")
        json_data = json.dumps([m.to_dict() for m in metrics_list], ensure_ascii=False, indent=2).encode("utf-8")
        ex1.download_button("Xuất CSV", data=csv_data, file_name=f"{run_name}.csv", mime="text/csv")
        ex2.download_button("Xuất JSON", data=json_data, file_name=f"{run_name}.json", mime="application/json")


def render_history_page(db: DatabaseManager) -> None:
    st.title("Lịch sử Phân tích (History)")
    st.caption("Tìm kiếm, lọc và xem lại chi tiết các lượt phát hiện Hallucination đã lưu trong SQLite.")

    f1, f2, f3 = st.columns([2, 1, 1])
    search_text = f1.text_input("Tìm kiếm theo câu hỏi / câu trả lời / ngữ cảnh")
    verdict_filter = f2.selectbox("Lọc theo Verdict", ["All", "Supported", "Contradicted", "Not Supported", "Uncertain"])
    method_filter = f3.selectbox("Lọc theo Phương pháp hoàn tất", ["All"] + METHOD_ORDER)

    records = db.list_analyses(
        search_text=search_text,
        verdict_filter=verdict_filter,
        method_filter=method_filter,
        limit=100,
    )

    if st.button("Xóa toàn bộ lịch sử", type="secondary"):
        deleted = db.clear_history()
        st.success(f"Đã xóa {deleted} bản ghi lịch sử.")
        st.rerun()

    if not records:
        st.info("Không có bản ghi lịch sử nào phù hợp.")
        return

    summary_df = pd.DataFrame(
        [
            {
                "id": r["id"],
                "created_at": r["created_at"][:19],
                "verdict": r["consensus_verdict"],
                "score": r["consensus_score"],
                "claims": r["total_claims"],
                "question": r["question"][:80],
            }
            for r in records
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    selected_id = st.selectbox("Xem chi tiết bản ghi ID:", [r["id"] for r in records])
    detail = db.get_analysis_detail(selected_id)
    if detail:
        ana = detail["analysis"]
        st.markdown(f"**Câu hỏi:** {ana['question']}")
        st.markdown(f"**Ngữ cảnh:** {ana['context']}")
        st.markdown(f"**Câu trả lời LLM:** {ana['answer']}")
        st.markdown(
            f"**Consensus:** {render_verdict_badge(ana['consensus_verdict'])} | Score = `{ana['consensus_score']}`",
            unsafe_allow_html=True,
        )
        if detail["methods"]:
            st.markdown("**Kết quả các phương pháp:**")
            st.dataframe(
                pd.DataFrame(detail["methods"])[
                    ["display_name", "status", "verdict", "hallucination_score", "support_score", "latency_ms", "explanation"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        if detail["claims"]:
            st.markdown("**Chi tiết từng Factual Claim:**")
            st.dataframe(
                pd.DataFrame(detail["claims"])[
                    ["method_name", "claim_index", "claim_text", "verdict", "hallucination_score", "reasoning"]
                ],
                use_container_width=True,
                hide_index=True,
            )

        if st.button("Xóa bản ghi này", key=f"del_{selected_id}"):
            db.delete_analysis(selected_id)
            st.success("Đã xóa bản ghi.")
            st.rerun()
