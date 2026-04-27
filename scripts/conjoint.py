"""Conjoint Analysis (CBC) + WTP + 模拟器。返回 dict 含质检报告。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .quality_report import QualityCheck, check_sample_size


def cbc_analysis(
    df: pd.DataFrame,
    respondent_col: str,
    task_col: str,
    alt_col: str,
    choice_col: str,
    attribute_cols: list[str],
) -> dict:
    """Choice-Based Conjoint。"""
    try:
        import statsmodels.api as sm
    except ImportError as e:
        raise ImportError("CBC 需要 statsmodels：pip install statsmodels") from e

    n_respondents = df[respondent_col].nunique()
    n_tasks = df.groupby(respondent_col)[task_col].nunique().mean()

    qc = QualityCheck(analysis_name=f"Conjoint Analysis (CBC)")
    qc.add(*check_sample_size(n_respondents, min_n=150, recommended_n=300, context="CBC 推荐"))
    qc.add(
        "每人任务数",
        "info" if n_tasks >= 6 else "warn",
        f"平均 {round(n_tasks, 1)} 个",
        f"每人 {round(n_tasks, 1)} 个选择任务" + (
            "（足够）" if n_tasks >= 6 else "（偏少，建议 8-12 个）"
        ),
        "" if n_tasks >= 6 else "增加每人任务数提高估计精度",
    )

    X = pd.get_dummies(df[attribute_cols], drop_first=True).astype(float)
    y = df[choice_col].values
    model = sm.Logit(y, sm.add_constant(X)).fit(disp=0)

    util_rows = []
    for attr in attribute_cols:
        levels = df[attr].unique()
        for lvl in levels:
            colname = f"{attr}_{lvl}"
            util = model.params.get(colname, 0)
            n_appearances = int((df[attr] == lvl).sum())
            util_rows.append({
                "属性": attr,
                "水平": str(lvl),
                "出现频次(N)": n_appearances,
                "部分效用": round(float(util), 4),
            })
    utilities = pd.DataFrame(util_rows)

    importance = []
    for attr in attribute_cols:
        sub = utilities[utilities["属性"] == attr]
        rng = sub["部分效用"].max() - sub["部分效用"].min()
        importance.append({"属性": attr, "极差": rng})
    imp_df = pd.DataFrame(importance)
    total = imp_df["极差"].sum()
    imp_df["重要性(%)"] = (imp_df["极差"] / total * 100).round(2) if total > 0 else 0
    imp_df = imp_df.sort_values("重要性(%)", ascending=False)

    # 模型拟合检查
    pseudo_r2 = float(model.prsquared)
    if pseudo_r2 < 0.1:
        qc.add("模型拟合", "warn", f"Pseudo R²={round(pseudo_r2, 3)}", "拟合度偏低，效用估计不太可靠", "")
    else:
        qc.add("模型拟合", "pass", f"Pseudo R²={round(pseudo_r2, 3)}", "拟合度可接受", "")

    return {
        "utilities": utilities,
        "relative_importance": imp_df,
        "summary": {
            "n_respondents": n_respondents,
            "n_tasks_per_person": round(n_tasks, 1),
            "n_obs": len(df),
            "log_likelihood": round(float(model.llf), 2),
            "pseudo_r2": round(pseudo_r2, 4),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def market_simulator(utilities: pd.DataFrame, scenarios: list[dict], method: str = "share_of_preference") -> dict:
    """市场份额模拟器。"""
    rows = []
    for sc in scenarios:
        name = sc.get("产品名", "Unknown")
        total_util = 0
        for attr, lvl in sc.items():
            if attr == "产品名":
                continue
            mask = (utilities["属性"] == attr) & (utilities["水平"] == str(lvl))
            if mask.any():
                total_util += utilities.loc[mask, "部分效用"].iloc[0]
        rows.append({"产品名": name, "总效用": round(total_util, 4)})

    sim = pd.DataFrame(rows)
    if method == "share_of_preference":
        exp_u = np.exp(sim["总效用"])
        sim["预测份额(%)"] = (exp_u / exp_u.sum() * 100).round(2)
    else:
        sim["预测份额(%)"] = 0.0
        sim.loc[sim["总效用"].idxmax(), "预测份额(%)"] = 100.0

    qc = QualityCheck(analysis_name="市场份额模拟")
    qc.add(
        "假设说明",
        "info",
        "share-of-preference",
        "softmax 假设受访者按效用比例选择，预测倾向（不是真实购买率）",
        "实际购买率会受品牌认知、铺货、营销等影响，份额是相对偏好",
    )
    return {"table": sim, "quality_check": qc.to_dict(), "_qc": qc}


def willingness_to_pay(utilities: pd.DataFrame, price_attribute: str) -> dict:
    """支付意愿。"""
    qc = QualityCheck(analysis_name=f"WTP 支付意愿")

    price_sub = utilities[utilities["属性"] == price_attribute].copy()
    price_sub["价格"] = pd.to_numeric(price_sub["水平"], errors="coerce")
    price_sub = price_sub.dropna(subset=["价格"])

    if len(price_sub) < 2:
        qc.add("价格水平数", "fail", f"{len(price_sub)}", "至少需要 2 个价格水平才能算 WTP", "")
        return {"table": pd.DataFrame(), "quality_check": qc.to_dict(), "_qc": qc}

    slope = float(np.polyfit(price_sub["价格"], price_sub["部分效用"], 1)[0])
    if slope >= 0:
        qc.add(
            "价格效用斜率",
            "warn",
            f"slope={round(slope, 4)}",
            "价格斜率为正/零，意味着价格越高效用越高（反常）",
            "可能样本噪声或非价格敏感市场",
        )
    else:
        qc.add("价格效用斜率", "pass", f"slope={round(slope, 4)}", "价格越高效用越低，符合经济学预期", "")

    rows = []
    for attr in utilities["属性"].unique():
        if attr == price_attribute:
            continue
        sub = utilities[utilities["属性"] == attr]
        baseline = sub["部分效用"].min()
        for _, row in sub.iterrows():
            delta = row["部分效用"] - baseline
            wtp = -delta / slope if slope != 0 else 0
            rows.append({
                "属性": attr,
                "水平": row["水平"],
                "出现频次(N)": row.get("出现频次(N)", 0),
                "效用变化": round(delta, 4),
                "WTP": round(wtp, 2),
            })

    return {"table": pd.DataFrame(rows), "quality_check": qc.to_dict(), "_qc": qc}
