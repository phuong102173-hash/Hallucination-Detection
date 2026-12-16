"""Interactive Plotly visualizations with graceful Altair/Streamlit fallback."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

try:
    import plotly.express as px
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def render_verdict_pie(st_module: Any, verdict_counts: Dict[str, int], title: str) -> None:
    verdict_order = ["Supported", "Contradicted", "Not Supported", "Uncertain"]
    total = sum(int(verdict_counts.get(label, 0) or 0) for label in verdict_order)
    if total == 0:
        st_module.info("Chưa có dữ liệu phân bố nhãn.")
        return

    # Keep all four classes visible, including classes with zero observations.
    df = pd.DataFrame(
        [{"Verdict": label, "Count": int(verdict_counts.get(label, 0) or 0)}
         for label in verdict_order]
    )
    if PLOTLY_AVAILABLE:
        color_map = {
            "Supported": "#198754",
            "Contradicted": "#dc3545",
            "Not Supported": "#ffc107",
            "Uncertain": "#6c757d",
        }
        fig = px.pie(
            df,
            names="Verdict",
            values="Count",
            title=title,
            hole=0.42,
            color="Verdict",
            category_orders={"Verdict": verdict_order},
            color_discrete_map=color_map,
        )
        fig.update_layout(margin=dict(t=45, b=20, l=20, r=20), height=340)
        st_module.plotly_chart(fig, use_container_width=True)
    else:
        st_module.subheader(title)
        st_module.bar_chart(df.set_index("Verdict"))


def render_method_scores_bar(
    st_module: Any,
    rows: List[Dict[str, Any]],
    x_col: str,
    y_col: str,
    title: str,
) -> None:
    if not rows:
        st_module.info("Chưa có dữ liệu điểm theo phương pháp.")
        return
    df = pd.DataFrame(rows).dropna(subset=[y_col])
    if df.empty:
        st_module.info("Chưa có phương pháp nào hoàn tất với điểm số hợp lệ.")
        return
    if PLOTLY_AVAILABLE:
        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            color=x_col,
            text_auto=".3f",
            title=title,
            range_y=[0, 1.05],
        )
        fig.update_layout(showlegend=False, margin=dict(t=45, b=20, l=20, r=20), height=350)
        st_module.plotly_chart(fig, use_container_width=True)
    else:
        st_module.subheader(title)
        st_module.bar_chart(df.set_index(x_col)[y_col])


def render_evaluation_comparison_bar(st_module: Any, eval_df: pd.DataFrame) -> None:
    if eval_df.empty:
        return
    metric_cols = [c for c in ["precision", "recall", "f1_score", "accuracy", "roc_auc"] if c in eval_df.columns]
    melted = eval_df.melt(id_vars=["method_name"], value_vars=metric_cols, var_name="Metric", value_name="Score")
    melted = melted.dropna(subset=["Score"])
    if melted.empty:
        return
    if PLOTLY_AVAILABLE:
        fig = px.bar(
            melted,
            x="method_name",
            y="Score",
            color="Metric",
            barmode="group",
            text_auto=".3f",
            title="So sánh các chỉ số đánh giá giữa các phương pháp",
            range_y=[0, 1.05],
        )
        fig.update_layout(margin=dict(t=45, b=20, l=20, r=20), height=380)
        st_module.plotly_chart(fig, use_container_width=True)
    else:
        st_module.bar_chart(eval_df.set_index("method_name")[metric_cols])


def render_confusion_matrix_chart(
    st_module: Any,
    cm: List[List[int]],
    method_name: str,
) -> None:
    if not cm or len(cm) != 2:
        return
    labels = ["Factual (0)", "Hallucinated (1)"]
    if PLOTLY_AVAILABLE:
        fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=[f"Pred: {l}" for l in labels],
                y=[f"True: {l}" for l in labels],
                text=[[str(v) for v in row] for row in cm],
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig.update_layout(
            title=f"Confusion Matrix - {method_name}",
            height=300,
            margin=dict(t=45, b=20, l=20, r=20),
        )
        st_module.plotly_chart(fig, use_container_width=True)
    else:
        cm_df = pd.DataFrame(cm, index=[f"True: {l}" for l in labels], columns=[f"Pred: {l}" for l in labels])
        st_module.dataframe(cm_df, use_container_width=True)
