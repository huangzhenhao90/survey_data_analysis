"""Persona 自动生成（基于聚类结果）。"""

from __future__ import annotations

import pandas as pd

from .cluster import profile_clusters


def build_personas(
    df: pd.DataFrame,
    cluster_col: str,
    demo_cols: list[str] = None,
    behavior_cols: list[str] = None,
    attitude_cols: list[str] = None,
) -> list[dict]:
    """
    把聚类结果翻译成 PM 看得懂的 persona 卡片。

    返回：[{cluster, size, size_pct, demographics, behaviors, attitudes}, ...]
    """
    demo_cols = demo_cols or []
    behavior_cols = behavior_cols or []
    attitude_cols = attitude_cols or []

    total = len(df)
    personas = []

    for cluster, sub in df.groupby(cluster_col):
        persona = {
            "cluster": cluster,
            "size": len(sub),
            "size_pct": round(len(sub) / total * 100, 2),
            "demographics": _summarize_cols(sub, demo_cols),
            "behaviors": _summarize_cols(sub, behavior_cols),
            "attitudes": _summarize_cols(sub, attitude_cols),
        }
        personas.append(persona)
    return personas


def _summarize_cols(sub: pd.DataFrame, cols: list[str]) -> dict:
    summary = {}
    for col in cols:
        if col not in sub.columns:
            continue
        if pd.api.types.is_numeric_dtype(sub[col]):
            summary[col] = {
                "mean": round(float(sub[col].mean()), 2),
                "median": round(float(sub[col].median()), 2),
            }
        else:
            top = sub[col].value_counts(normalize=True).head(2)
            summary[col] = {
                "top": top.index[0] if len(top) > 0 else None,
                "top_pct": round(float(top.iloc[0] * 100), 2) if len(top) > 0 else 0,
            }
    return summary


def render_personas_markdown(personas: list[dict], names: dict | None = None) -> str:
    """
    渲染 persona 卡片为 Markdown 格式。

    names: 可选，{cluster_id: 自定义 persona 名} 映射
    """
    names = names or {}
    lines = ["# 用户 Persona 卡片\n"]
    for p in personas:
        cluster = p["cluster"]
        name = names.get(cluster, f"群 {cluster}")
        lines.append(f"## {name}")
        lines.append(f"**规模**: {p['size']} 人 ({p['size_pct']}%)\n")

        for section_name, section_key in [
            ("人口统计", "demographics"),
            ("行为特征", "behaviors"),
            ("态度倾向", "attitudes"),
        ]:
            section = p.get(section_key, {})
            if not section:
                continue
            lines.append(f"### {section_name}")
            for col, info in section.items():
                if "mean" in info:
                    lines.append(f"- **{col}**: 均值 {info['mean']}，中位 {info['median']}")
                else:
                    lines.append(f"- **{col}**: {info['top']} ({info['top_pct']}%)")
            lines.append("")
    return "\n".join(lines)
