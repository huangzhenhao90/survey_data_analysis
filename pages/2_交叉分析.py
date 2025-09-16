from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app_utils import compute_crosstab, dataframe_to_csv_bytes, load_csv


NORMALIZE_MAP = {
    "频数": None,
    "行百分比": "index",
    "列百分比": "columns",
    "总体百分比": "all",
}


def _render_preview(df: pd.DataFrame) -> None:
    with st.expander("查看原始数据", expanded=False):
        st.dataframe(df.head(100), use_container_width=True)


def _prepare_plot_data(
    long_df: pd.DataFrame,
    column: str,
    group: str | None,
) -> pd.DataFrame:
    plot_df = long_df.copy()
    # 去除“全部”行/列，避免影响可视化
    plot_df = plot_df[plot_df["行变量"] != "All"]
    if column in plot_df.columns:
        plot_df = plot_df[plot_df[column] != "All"]
    if group and group in plot_df.columns:
        plot_df = plot_df[plot_df[group] != "All"]
    return plot_df


def _render_chart(
    long_df: pd.DataFrame,
    row: str,
    column: str,
    group: str | None,
    chart_type: str,
    normalize_label: str,
) -> None:
    plot_df = _prepare_plot_data(long_df, column, group)

    if plot_df.empty:
        st.info("没有可用于绘图的数据。")
        return

    value_label = "百分比(%)" if normalize_label != "频数" else "频数"
    plot_df = plot_df.copy()
    if value_label == "百分比(%)":
        plot_df["显示值"] = plot_df["数值"].astype(float).round(2)
    else:
        plot_df["显示值"] = plot_df["数值"]

    if chart_type == "堆叠柱状图":
        fig = px.bar(
            plot_df,
            x="行变量",
            y="数值",
            color=column,
            text="显示值",
            facet_col=group if group else None,
            barmode="stack",
        )
    elif chart_type == "并列柱状图":
        fig = px.bar(
            plot_df,
            x="行变量",
            y="数值",
            color=column,
            text="显示值",
            facet_col=group if group else None,
            barmode="group",
        )
    else:
        if group:
            fig = px.density_heatmap(
                plot_df,
                x=column,
                y="行变量",
                z="数值",
                facet_col=group,
                color_continuous_scale="Blues",
            )
        else:
            fig = px.density_heatmap(
                plot_df,
                x=column,
                y="行变量",
                z="数值",
                color_continuous_scale="Blues",
            )

    fig.update_layout(
        title=f"{row} vs. {column}{' by ' + group if group else ''} - {normalize_label}",
        yaxis_title=row,
        xaxis_title=column,
        legend_title=column,
    )

    if chart_type in {"堆叠柱状图", "并列柱状图"}:
        text_template = "%{text:.2f}%" if value_label == "百分比(%)" else "%{text}"
        fig.update_traces(texttemplate=text_template)
        fig.update_yaxes(title=value_label)
    else:
        fig.update_coloraxes(colorbar_title=value_label)

    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="交叉分析", layout="wide")
    st.title("交叉分析")

    uploaded_file = st.sidebar.file_uploader("上传 CSV 文件", type=["csv"])
    if uploaded_file is None:
        st.info("请上传 CSV 文件以执行交叉分析。")
        return

    try:
        df = load_csv(uploaded_file)
    except Exception as error:  # pragma: no cover - Streamlit runtime feedback
        st.error(f"读取 CSV 文件失败：{error}")
        return

    st.sidebar.metric("样本量", f"{len(df):,}")
    st.sidebar.metric("字段数", f"{df.shape[1]:,}")

    _render_preview(df)

    if df.empty:
        st.warning("数据为空，无法进行交叉分析。")
        return

    row = st.selectbox("行变量", options=df.columns.tolist())
    available_columns = [col for col in df.columns if col != row]
    if not available_columns:
        st.warning("交叉分析至少需要两个不同的字段。")
        return
    column = st.selectbox("列变量", options=available_columns)
    group = st.selectbox(
        "可选分组维度（用于拆分可视化）",
        options=["（不使用）"] + [col for col in df.columns if col not in {row, column}],
    )
    group_value = None if group == "（不使用）" else group

    normalize_label = st.selectbox("显示方式", list(NORMALIZE_MAP.keys()))
    normalize = NORMALIZE_MAP[normalize_label]

    dropna = st.checkbox("忽略缺失值", value=True)
    margins = st.checkbox("显示合计", value=False)
    chart_type = st.selectbox("图表类型", ["堆叠柱状图", "并列柱状图", "热力图"])

    table, long_df = compute_crosstab(
        df,
        row=row,
        column=column,
        group=group_value,
        normalize=normalize,
        dropna=dropna,
        margins=margins,
    )

    st.subheader("交叉表")
    display_table = table * 100 if normalize else table
    if normalize:
        st.caption("表格中的数值为百分比。")
    st.dataframe(display_table, use_container_width=True)

    st.download_button(
        "下载交叉表",
        data=dataframe_to_csv_bytes(display_table.reset_index()),
        file_name="crosstab.csv",
        mime="text/csv",
    )

    st.subheader("可视化")
    _render_chart(long_df, row, column, group_value, chart_type, normalize_label)


if __name__ == "__main__":
    main()

