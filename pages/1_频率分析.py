from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from app_utils import (
    booleanize,
    dataframe_to_csv_bytes,
    explode_delimited_series,
    frequency_table,
    load_csv,
)


def _render_preview(df: pd.DataFrame) -> None:
    with st.expander("数据预览", expanded=False):
        st.dataframe(df.head(50), use_container_width=True)


def _plot_frequency_chart(
    summary_df: pd.DataFrame,
    label_column: str,
    chart_type: str,
    title: str,
) -> None:
    if summary_df.empty:
        st.info("暂无可视化数据。")
        return

    if chart_type == "柱状图":
        fig = px.bar(summary_df, x=label_column, y="百分比(%)", text="百分比(%)")
    elif chart_type == "条形图":
        fig = px.bar(
            summary_df,
            x="百分比(%)",
            y=label_column,
            orientation="h",
            text="百分比(%)",
        )
    else:
        fig = px.pie(summary_df, values="百分比(%)", names=label_column, hole=0.2)

    fig.update_traces(texttemplate="%{text:.2f}%" if chart_type != "饼图" else "%{percent:.2%}")
    fig.update_layout(title=title, yaxis_title="百分比(%)", xaxis_title="频率")
    st.plotly_chart(fig, use_container_width=True)


def _single_choice_analysis(df: pd.DataFrame) -> None:
    st.subheader("单列/单选题分析")
    column = st.selectbox("选择要分析的列", options=df.columns.tolist())
    dropna = st.checkbox("忽略空值", value=True)
    top_n = st.slider("仅展示前 N 个选项", min_value=0, max_value=20, value=0)
    chart_type = st.selectbox("选择图表类型", ["柱状图", "条形图", "饼图"])

    summary = frequency_table(df[column], dropna=dropna, top_n=top_n or None)
    summary = summary.rename(columns={"取值": column})

    st.write("频数表")
    st.dataframe(summary, use_container_width=True)

    st.download_button(
        "下载频数表",
        data=dataframe_to_csv_bytes(summary),
        file_name=f"frequency_{column}.csv",
        mime="text/csv",
    )

    _plot_frequency_chart(summary, column, chart_type, f"{column} 百分比分布")


def _multi_choice_delimited(df: pd.DataFrame) -> Optional[pd.Series]:
    source_column = st.selectbox("选择包含多选答案的列", options=df.columns.tolist())
    delimiter = st.text_input("多选项之间的分隔符", value=";")
    if not delimiter:
        st.warning("请输入有效的分隔符。")
        return None

    exploded = explode_delimited_series(df[source_column], delimiter)
    if exploded.empty:
        st.info("未解析到有效的多选值，请检查分隔符或原始数据格式。")
        return None
    return exploded


def _multi_choice_indicator(df: pd.DataFrame) -> Optional[pd.Series]:
    selected_columns = st.multiselect("选择代表多选项的列", options=df.columns.tolist())
    if not selected_columns:
        st.info("请选择至少一个列。")
        return None

    indicator_df = pd.DataFrame({column: booleanize(df[column]) for column in selected_columns})
    stacked = indicator_df.melt(var_name="选项", value_name="是否选择")
    return stacked.loc[stacked["是否选择"], "选项"]


def _multi_choice_analysis(df: pd.DataFrame) -> None:
    st.subheader("多选题分析")
    mode = st.radio("请选择多选数据结构", ["单列（以分隔符拆分）", "多列（指示变量）"])

    if mode == "单列（以分隔符拆分）":
        series = _multi_choice_delimited(df)
    else:
        series = _multi_choice_indicator(df)

    if series is None:
        return

    top_n = st.slider("仅展示前 N 个选项", min_value=0, max_value=30, value=0, key="multi_top")
    chart_type = st.selectbox("选择图表类型", ["柱状图", "条形图", "饼图"], key="multi_chart")

    summary = frequency_table(series, dropna=True, top_n=top_n or None)
    summary = summary.rename(columns={"取值": "选项"})

    st.write("多选题汇总")
    st.dataframe(summary, use_container_width=True)

    st.download_button(
        "下载多选题汇总",
        data=dataframe_to_csv_bytes(summary),
        file_name="multi_choice_summary.csv",
        mime="text/csv",
    )

    _plot_frequency_chart(summary, "选项", chart_type, "多选题选项占比")


def main() -> None:
    st.set_page_config(page_title="频率分析", layout="wide")
    st.title("频率分析")

    uploaded_file = st.sidebar.file_uploader("上传 CSV 文件", type=["csv"])
    if uploaded_file is None:
        st.info("请在侧边栏上传 CSV 文件以进行频率分析。")
        return

    try:
        df = load_csv(uploaded_file)
    except Exception as error:  # pragma: no cover - Streamlit runtime feedback
        st.error(f"读取 CSV 文件失败：{error}")
        return

    st.sidebar.metric("样本量", f"{len(df):,}")
    st.sidebar.metric("字段数", f"{df.shape[1]:,}")

    _render_preview(df)

    analysis_type = st.radio("选择题型", ["单选题/单列", "多选题"])

    if analysis_type == "单选题/单列":
        _single_choice_analysis(df)
    else:
        _multi_choice_analysis(df)


if __name__ == "__main__":
    main()

