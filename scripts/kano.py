"""Kano 模型。返回 dict 含质检报告。"""

from __future__ import annotations

import pandas as pd

from .quality_report import QualityCheck, check_sample_size

# Kano 评估矩阵
KANO_MATRIX = {
    (1, 1): "Q", (1, 2): "A", (1, 3): "A", (1, 4): "A", (1, 5): "O",
    (2, 1): "R", (2, 2): "I", (2, 3): "I", (2, 4): "I", (2, 5): "M",
    (3, 1): "R", (3, 2): "I", (3, 3): "I", (3, 4): "I", (3, 5): "M",
    (4, 1): "R", (4, 2): "I", (4, 3): "I", (4, 4): "I", (4, 5): "M",
    (5, 1): "R", (5, 2): "R", (5, 3): "R", (5, 4): "R", (5, 5): "Q",
}

KANO_LABELS = {
    "M": "必备型 (Must-be)",
    "O": "期望型 (One-dimensional)",
    "A": "魅力型 (Attractive)",
    "I": "无差异 (Indifferent)",
    "R": "反向型 (Reverse)",
    "Q": "可疑 (Questionable)",
}


def kano_analysis(
    df: pd.DataFrame,
    functional_cols: list[str],
    dysfunctional_cols: list[str],
    feature_names: list[str] = None,
) -> dict:
    """Kano 模型分析。返回每个功能的分类（M/O/A/I/R）+ Better/Worse 系数。"""
    feature_names = feature_names or functional_cols
    n_total = len(df)

    qc = QualityCheck(analysis_name=f"Kano 模型 ({len(functional_cols)} 功能)")
    qc.add(*check_sample_size(n_total, min_n=100, recommended_n=300, context="Kano 推荐"))

    rows = []
    n_q_high = []
    for f_col, d_col, name in zip(functional_cols, dysfunctional_cols, feature_names):
        sub = df[[f_col, d_col]].apply(pd.to_numeric, errors="coerce").dropna()
        n_valid = len(sub)
        if n_valid == 0:
            continue

        sub = sub.copy()
        sub["category"] = sub.apply(
            lambda r: KANO_MATRIX.get((int(r[f_col]), int(r[d_col])), "I"),
            axis=1,
        )
        cat_counts = sub["category"].value_counts()
        cat_pct = sub["category"].value_counts(normalize=True) * 100

        m, o, a, i, r, q = (
            float(cat_pct.get("M", 0)),
            float(cat_pct.get("O", 0)),
            float(cat_pct.get("A", 0)),
            float(cat_pct.get("I", 0)),
            float(cat_pct.get("R", 0)),
            float(cat_pct.get("Q", 0)),
        )
        m_n = int(cat_counts.get("M", 0))
        o_n = int(cat_counts.get("O", 0))
        a_n = int(cat_counts.get("A", 0))
        i_n = int(cat_counts.get("I", 0))
        r_n = int(cat_counts.get("R", 0))
        q_n = int(cat_counts.get("Q", 0))

        denom = a + o + m + i
        better = (a + o) / denom if denom > 0 else 0
        worse = -(o + m) / denom if denom > 0 else 0

        ranked = sorted([("M", m), ("O", o), ("A", a), ("R", r)], key=lambda x: x[1], reverse=True)
        dominant = ranked[0][0] if ranked[0][1] > i else "I"

        rows.append({
            "功能": name,
            "N(有效)": n_valid,
            "M_频次": m_n, "M%": round(m, 2),
            "O_频次": o_n, "O%": round(o, 2),
            "A_频次": a_n, "A%": round(a, 2),
            "I_频次": i_n, "I%": round(i, 2),
            "R_频次": r_n, "R%": round(r, 2),
            "Q_频次": q_n, "Q%": round(q, 2),
            "主导类型": KANO_LABELS[dominant],
            "Better系数": round(better, 3),
            "Worse系数": round(worse, 3),
        })

        # Q 占比异常高的功能（受访者乱填）
        if q > 5:
            n_q_high.append(f"{name}({round(q, 1)}%)")

    table = pd.DataFrame(rows)

    if n_q_high:
        qc.add(
            "可疑回答",
            "warn",
            f"{len(n_q_high)} 个功能 Q>5%",
            f"以下功能可疑回答比例偏高（提示受访者乱答）：{', '.join(n_q_high)}",
            "如果整体 Q 比例普遍偏高，考虑剔除这部分样本",
        )
    else:
        qc.add("可疑回答", "pass", "全部 Q≤5%", "受访者回答合理", "")

    qc.add(
        "类型解读",
        "info",
        "M/O/A/I/R",
        "必备(M)：基础不可少；期望(O)：越多越好；魅力(A)：惊喜加分；无差异(I)：不重要；反向(R)：做了反扣分",
        "Better 系数高=有它会大幅加分；Worse 系数绝对值大=没它会大幅扣分",
    )

    return {"table": table, "summary": {"n_features": len(rows), "n_obs": n_total}, "quality_check": qc.to_dict(), "_qc": qc}
