"""MaxDiff（Best-Worst Scaling）。返回 dict 含质检报告。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .quality_report import QualityCheck, check_sample_size


def maxdiff_count_analysis(
    df: pd.DataFrame,
    respondent_col: str,
    task_col: str,
    item_col: str,
    best_col: str,
    worst_col: str,
) -> dict:
    """MaxDiff 计数分析。"""
    n_respondents = df[respondent_col].nunique()

    qc = QualityCheck(analysis_name="MaxDiff (计数法)")
    qc.add(*check_sample_size(n_respondents, min_n=200, recommended_n=500, context="MaxDiff 推荐"))

    grouped = df.groupby(item_col).agg(
        best_count=(best_col, "sum"),
        worst_count=(worst_col, "sum"),
        appearance=(item_col, "count"),
    )
    grouped["score"] = (grouped["best_count"] - grouped["worst_count"]) / grouped["appearance"]

    s_min, s_max = grouped["score"].min(), grouped["score"].max()
    if s_max > s_min:
        grouped["score_normalized"] = ((grouped["score"] - s_min) / (s_max - s_min) * 100).round(2)
    else:
        grouped["score_normalized"] = 50

    grouped = grouped.sort_values("score_normalized", ascending=False)
    grouped["rank"] = range(1, len(grouped) + 1)
    table = grouped.reset_index()

    # 检查每个 item 出现频次是否均衡（设计平衡性）
    appear_min = int(table["appearance"].min())
    appear_max = int(table["appearance"].max())
    if appear_max / max(appear_min, 1) > 1.5:
        qc.add(
            "设计平衡性",
            "warn",
            f"出现频次 {appear_min}-{appear_max}",
            "各 item 出现频次差异大（>1.5 倍），结果可能受设计偏差影响",
            "建议用 Sawtooth/Lighthouse 等专业工具生成平衡设计",
        )
    else:
        qc.add(
            "设计平衡性",
            "pass",
            f"出现频次 {appear_min}-{appear_max}",
            "各 item 出现频次均衡",
            "",
        )

    # item 数检查
    n_items = len(table)
    qc.add(
        "Item 数",
        "info",
        f"{n_items} 个",
        f"测试 {n_items} 个 item" + (
            "（合理，5-30 个最佳）" if 5 <= n_items <= 30 else "（建议控制在 5-30 个）"
        ),
        "" if 5 <= n_items <= 30 else "item 太多受访者疲劳，太少差异化不强",
    )

    return {
        "table": table,
        "summary": {
            "n_respondents": n_respondents,
            "n_items": n_items,
            "n_obs": len(df),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def maxdiff_logit_utilities(
    df: pd.DataFrame,
    respondent_col: str,
    task_col: str,
    item_col: str,
    best_col: str,
    worst_col: str,
) -> dict:
    """MaxDiff 聚合 logit 估计。"""
    n_respondents = df[respondent_col].nunique()
    qc = QualityCheck(analysis_name="MaxDiff (Logit)")
    qc.add(*check_sample_size(n_respondents, min_n=200, recommended_n=500))

    items = df[item_col].unique()
    rows = []
    for item in items:
        sub = df[df[item_col] == item]
        b = int(sub[best_col].sum())
        w = int(sub[worst_col].sum())
        n = len(sub)
        # 拉普拉斯平滑
        logit_score = np.log((b + 0.5) / (n - b + 0.5)) - np.log((w + 0.5) / (n - w + 0.5))
        rows.append({
            "item": item,
            "出现频次(N)": n,
            "best频次": b,
            "worst频次": w,
            "best率(%)": round(b / n * 100, 2) if n > 0 else 0,
            "worst率(%)": round(w / n * 100, 2) if n > 0 else 0,
            "utility": round(logit_score, 3),
        })

    out = pd.DataFrame(rows)
    exp_u = np.exp(out["utility"])
    out["偏好概率(%)"] = (exp_u / exp_u.sum() * 100).round(2)
    out = out.sort_values("偏好概率(%)", ascending=False).reset_index(drop=True)

    qc.add(
        "方法说明",
        "info",
        "logit 估计",
        "比简单计数法更稳健，对低频 item 也适用（拉普拉斯平滑避免 0 概率）",
        "",
    )

    return {"table": out, "quality_check": qc.to_dict(), "_qc": qc}
