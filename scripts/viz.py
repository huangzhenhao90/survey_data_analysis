"""可视化图表（Plotly）。"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def create_bar_chart(df: pd.DataFrame, x: str, y: str, title: str = ""):
    fig = px.bar(df, x=x, y=y, text=y, title=title)
    fig.update_traces(texttemplate="%{text:.1f}")
    return fig


def create_pie_chart(df: pd.DataFrame, values: str, names: str, title: str = ""):
    return px.pie(df, values=values, names=names, title=title, hole=0.2)


def create_heatmap(crosstab: pd.DataFrame, title: str = ""):
    return px.imshow(
        crosstab,
        text_auto=".1f",
        color_continuous_scale="Blues",
        title=title,
    )


def create_ipa_matrix(
    df: pd.DataFrame,
    importance_col: str,
    performance_col: str,
    label_col: str,
    title: str = "Importance-Performance Matrix",
):
    """
    重要性-表现矩阵（IPA）四象限散点图。
    自动以两列均值为分割线。
    """
    imp_mean = df[importance_col].mean()
    perf_mean = df[performance_col].mean()

    fig = px.scatter(
        df,
        x=performance_col,
        y=importance_col,
        text=label_col,
        title=title,
    )
    fig.update_traces(textposition="top center")
    fig.add_hline(y=imp_mean, line_dash="dash", line_color="gray")
    fig.add_vline(x=perf_mean, line_dash="dash", line_color="gray")

    # 四象限标注
    annotations = [
        dict(x=df[performance_col].max(), y=df[importance_col].max(),
             text="维持区", showarrow=False, xanchor="right", yanchor="top"),
        dict(x=df[performance_col].min(), y=df[importance_col].max(),
             text="待改进区", showarrow=False, xanchor="left", yanchor="top"),
        dict(x=df[performance_col].min(), y=df[importance_col].min(),
             text="次要区", showarrow=False, xanchor="left", yanchor="bottom"),
        dict(x=df[performance_col].max(), y=df[importance_col].min(),
             text="过度投入区", showarrow=False, xanchor="right", yanchor="bottom"),
    ]
    for a in annotations:
        fig.add_annotation(**a)
    return fig


def create_funnel_chart(stages: list[str], values: list[float], title: str = ""):
    """品牌漏斗图。"""
    return go.Figure(go.Funnel(y=stages, x=values, textinfo="value+percent initial")).update_layout(title=title)
