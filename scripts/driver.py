"""
驱动因素分析与 IPA 矩阵。返回 dict 含质检报告。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .quality_report import (
    QualityCheck,
    check_r_squared,
    check_sample_size,
    check_vif,
)


def driver_analysis(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    method: str = "auto",
    standardize: bool = True,
) -> dict:
    """
    驱动因素分析（解释型回归）。返回 dict：
      coefficients: DataFrame[变量, 标准化系数, p值, VIF, 显著]
      ranking: 按 |β| 排序的变量列表
      quality_check: 质检（含 VIF/R²/样本量）
    """
    try:
        import statsmodels.api as sm
    except ImportError as e:
        raise ImportError("驱动分析需要 statsmodels：pip install statsmodels") from e

    sub = df[[target] + predictors].apply(pd.to_numeric, errors="coerce").dropna()
    n_obs = len(sub)
    y = sub[target]
    X = sub[predictors]

    qc = QualityCheck(analysis_name=f"驱动因素分析 - {target}")

    # 自动派发
    if method == "auto":
        if set(y.unique()).issubset({0, 1}):
            method = "logistic"
        elif y.nunique() <= 7 and y.dtype.kind in "if":
            method = "ordinal"
        else:
            method = "linear"

    qc.add(
        "回归类型",
        "info",
        method,
        {
            "linear": "目标是连续变量，用线性回归",
            "logistic": "目标是 0/1，用逻辑回归",
            "ordinal": "目标是有序类别（如 1-5 满意度），用有序逻辑回归",
        }.get(method, method),
        "",
    )

    # 样本量：经验法则 N >= 10 * 变量数
    n_predictors = len(predictors)
    qc.add(
        *check_sample_size(
            n_obs,
            min_n=max(30, n_predictors * 10),
            recommended_n=max(100, n_predictors * 20),
            context=f"{n_predictors} 个变量",
        )
    )

    X_std = (X - X.mean()) / X.std() if standardize else X
    X_with_const = sm.add_constant(X_std)

    r2 = pseudo_r2 = None
    if method == "linear":
        model = sm.OLS(y, X_with_const).fit()
        r2 = float(model.rsquared)
        qc.add(*check_r_squared(r2))
    elif method == "logistic":
        model = sm.Logit(y, X_with_const).fit(disp=0)
        pseudo_r2 = float(model.prsquared)
        qc.add(
            "Pseudo R²",
            "info",
            f"{round(pseudo_r2, 3)}",
            "Pseudo R² 与线性 R² 不直接可比，>0.2 算解释力可以",
            "",
        )
    elif method == "ordinal":
        try:
            from statsmodels.miscmodels.ordinal_model import OrderedModel
        except ImportError as e:
            raise ImportError("Ordinal Logit 需要新版 statsmodels") from e
        model = OrderedModel(y, X_std, distr="logit").fit(method="bfgs", disp=0)
        pseudo_r2 = float(model.prsquared) if hasattr(model, "prsquared") else None

    # VIF
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    vif_dict = {}
    for i, col in enumerate(predictors):
        try:
            vif_dict[col] = float(variance_inflation_factor(X.values, i))
        except Exception:
            vif_dict[col] = np.nan
    qc.add(*check_vif(vif_dict))

    # 系数表
    rows = []
    n_significant = 0
    for col in predictors:
        if col not in model.params.index:
            continue
        coef = float(model.params[col])
        p = float(model.pvalues[col]) if col in model.pvalues.index else np.nan
        is_sig = p < 0.05
        if is_sig:
            n_significant += 1
        rows.append({
            "变量": col,
            "标准化系数(β)": round(coef, 4),
            "p值": round(p, 4),
            "VIF": round(vif_dict.get(col, np.nan), 2),
            "显著(p<0.05)": is_sig,
        })
    coef_df = pd.DataFrame(rows).sort_values("标准化系数(β)", key=abs, ascending=False)

    # 显著变量数
    qc.add(
        "显著变量",
        "info",
        f"{n_significant}/{n_predictors}",
        f"{n_predictors} 个变量中 {n_significant} 个显著",
        "" if n_significant > 0 else "无变量显著，可能样本不够或目标变量无解释",
    )

    return {
        "method": method,
        "coefficients": coef_df,
        "ranking": coef_df["变量"].tolist(),
        "summary": {
            "n_obs": n_obs,
            "n_predictors": n_predictors,
            "r_squared": round(r2, 4) if r2 is not None else None,
            "pseudo_r_squared": round(pseudo_r2, 4) if pseudo_r2 is not None else None,
            "n_significant": n_significant,
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def importance_performance_matrix(
    df: pd.DataFrame,
    satisfaction_col: str,
    attribute_cols: list[str],
    importance_method: str = "correlation",
) -> dict:
    """
    重要性-表现矩阵（IPA）。返回 dict 含 table + 质检。
    """
    sub = df[[satisfaction_col] + attribute_cols].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    n_obs = len(sub)

    qc = QualityCheck(analysis_name=f"IPA 矩阵 - {satisfaction_col}")
    qc.add(*check_sample_size(n_obs))

    performance = sub[attribute_cols].mean()

    if importance_method == "correlation":
        importance = sub[attribute_cols].corrwith(sub[satisfaction_col])
        qc.add(
            "重要性来源",
            "info",
            "相关系数",
            "用每个属性与总满意度的 Pearson 相关作为「隐含重要性」",
            "",
        )
    elif importance_method == "regression":
        result = driver_analysis(sub, satisfaction_col, attribute_cols, method="linear")
        importance = result["coefficients"].set_index("变量")["标准化系数(β)"]
        importance = importance.reindex(attribute_cols)
        qc.add(
            "重要性来源",
            "info",
            "回归标准化系数",
            "用回归 β 系数作为重要性，能控制属性间共线性（比相关系数稳）",
            "",
        )
    else:
        raise ValueError(f"未知 importance_method: {importance_method}")

    perf_mean = performance.mean()
    imp_mean = importance.mean()

    rows = []
    quadrant_count = {"维持区": 0, "待改进区": 0, "次要区": 0, "过度投入区": 0}
    for attr in attribute_cols:
        imp = float(importance[attr])
        perf = float(performance[attr])
        n_attr = int(sub[attr].notna().sum())
        if imp >= imp_mean and perf >= perf_mean:
            quadrant = "维持区"
        elif imp >= imp_mean and perf < perf_mean:
            quadrant = "待改进区"
        elif imp < imp_mean and perf < perf_mean:
            quadrant = "次要区"
        else:
            quadrant = "过度投入区"
        quadrant_count[quadrant] += 1
        rows.append({
            "属性": attr,
            "N": n_attr,
            "重要性": round(imp, 3),
            "表现(均值)": round(perf, 3),
            "象限": quadrant,
        })

    table = pd.DataFrame(rows).sort_values("重要性", ascending=False).reset_index(drop=True)

    # 质检：待改进区告警
    if quadrant_count["待改进区"] > 0:
        urgent = table[table["象限"] == "待改进区"]["属性"].tolist()
        qc.add(
            "待改进区",
            "warn",
            f"{len(urgent)} 个属性",
            f"以下属性重要但表现差，建议优先改进：{', '.join(urgent)}",
            "",
        )
    else:
        qc.add("待改进区", "pass", "0 个属性", "没有「重要但表现差」的属性，整体表现良好", "")

    return {"table": table, "quadrant_count": quadrant_count, "quality_check": qc.to_dict(), "_qc": qc}


def implicit_vs_stated_importance(
    df: pd.DataFrame,
    satisfaction_col: str,
    attribute_cols: list[str],
    stated_importance_cols: list[str],
) -> dict:
    """Stated vs Implicit 重要性对比。"""
    sub = df[[satisfaction_col] + attribute_cols + stated_importance_cols].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    n_obs = len(sub)

    implicit = sub[attribute_cols].corrwith(sub[satisfaction_col])
    stated = sub[stated_importance_cols].mean()

    def _scale(s):
        return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s

    imp_norm = _scale(implicit.reset_index(drop=True))
    stat_norm = _scale(stated.reset_index(drop=True))

    rows = []
    for i, attr in enumerate(attribute_cols):
        gap = imp_norm[i] - stat_norm[i]
        if gap > 0.2:
            label = "隐性驱动（用户低估）"
        elif gap < -0.2:
            label = "口头重要（用户高估）"
        else:
            label = "一致"
        rows.append({
            "属性": attr,
            "N": int(sub[attr].notna().sum()),
            "Stated重要性": round(float(stated.iloc[i]), 3),
            "Implicit重要性": round(float(implicit.iloc[i]), 3),
            "差距(标准化)": round(float(gap), 3),
            "类型": label,
        })
    table = pd.DataFrame(rows).sort_values("差距(标准化)", ascending=False).reset_index(drop=True)

    qc = QualityCheck(analysis_name="Stated vs Implicit 重要性对比")
    qc.add(*check_sample_size(n_obs))
    n_hidden = int((table["类型"] == "隐性驱动（用户低估）").sum())
    n_overrated = int((table["类型"] == "口头重要（用户高估）").sum())
    qc.add(
        "差异分布",
        "info",
        f"{n_hidden} 隐性 / {n_overrated} 高估",
        f"用户低估了 {n_hidden} 个属性的重要性，高估了 {n_overrated} 个",
        "重点关注「隐性驱动」类——用户嘴上不说但其实很重要",
    )

    return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}


def penalty_reward_analysis(
    df: pd.DataFrame,
    satisfaction_col: str,
    attribute_cols: list[str],
    threshold_top: int = 4,
    threshold_bottom: int = 2,
) -> dict:
    """Penalty-Reward 对比分析。"""
    import statsmodels.api as sm

    sub = df[[satisfaction_col] + attribute_cols].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    n_obs = len(sub)
    y = sub[satisfaction_col]

    rows = []
    for attr in attribute_cols:
        s = sub[attr]
        reward = (s >= threshold_top).astype(int)
        penalty = (s <= threshold_bottom).astype(int)
        X = pd.DataFrame({"reward": reward, "penalty": penalty})
        X = sm.add_constant(X)
        try:
            model = sm.OLS(y, X).fit()
            r_coef = model.params["reward"]
            p_coef = model.params["penalty"]
        except Exception:
            r_coef = p_coef = np.nan

        if abs(r_coef) > abs(p_coef) * 1.3:
            label = "激励型（做好了大幅加分）"
        elif abs(p_coef) > abs(r_coef) * 1.3:
            label = "保健型（做不好严重扣分）"
        else:
            label = "表现型（线性影响）"

        rows.append({
            "属性": attr,
            "Reward N": int(reward.sum()),
            "Penalty N": int(penalty.sum()),
            "Reward系数": round(float(r_coef), 3),
            "Penalty系数": round(float(p_coef), 3),
            "类型": label,
        })
    table = pd.DataFrame(rows)

    qc = QualityCheck(analysis_name="Penalty-Reward 分析")
    qc.add(*check_sample_size(n_obs))
    qc.add(
        "类型解读",
        "info",
        "保健 / 激励 / 表现",
        "保健型：必须做好（不做好严重扣分）；激励型：做好有惊喜；表现型：线性影响",
        "",
    )

    return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}
