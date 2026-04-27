"""
显著性检验：自动派发 t/ANOVA/卡方等。每个返回 dict 含质检报告。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .quality_report import (
    QualityCheck,
    check_chi2_expected,
    check_effect_size,
    check_p_value,
    check_sample_size,
)


def compare_groups(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    test: str = "auto",
    alpha: float = 0.05,
) -> dict:
    """
    自动派发显著性检验。返回 dict 含 result + group_summary + quality_check。

    自动规则：
      - 数值变量 + 2 组：正态 → t 检验；非正态 → Mann-Whitney U
      - 数值变量 + 3+ 组：正态 → ANOVA；非正态 → Kruskal-Wallis
      - 类别 × 类别：卡方
    """
    from scipy import stats

    sub = df[[value_col, group_col]].dropna()
    groups = sub[group_col].unique()
    n_groups = len(groups)

    qc = QualityCheck(analysis_name=f"分群对比 - {value_col} × {group_col}")

    if n_groups < 2:
        qc.add("分组", "fail", f"{n_groups} 组", "至少需要 2 组才能做对比", "")
        return {"result": None, "quality_check": qc.to_dict(), "_qc": qc}

    is_numeric = pd.api.types.is_numeric_dtype(sub[value_col])

    # 各组样本量
    group_n = sub.groupby(group_col).size()

    if test == "auto":
        if is_numeric:
            normal = True
            for g in groups:
                vals = sub.loc[sub[group_col] == g, value_col]
                if len(vals) >= 8 and len(vals) < 5000:
                    _, p = stats.shapiro(vals)
                    if p < 0.05:
                        normal = False
                        break
            if n_groups == 2:
                test = "ttest" if normal else "mannwhitney"
            else:
                test = "anova" if normal else "kruskal"
        else:
            test = "chi2"

    result = {"test": test, "n_total": len(sub), "n_groups": n_groups}

    # 各组样本量检查
    min_group_n = int(group_n.min())
    max_group_n = int(group_n.max())
    qc.add(*check_sample_size(min_group_n, context=f"最小群"))
    if max_group_n / max(min_group_n, 1) > 10:
        qc.add(
            "组间样本悬殊",
            "warn",
            f"最大/最小 = {max_group_n}/{min_group_n}",
            "两组样本量差距 10 倍以上，t/ANOVA 的方差齐性假设可能不满足",
            "已默认使用 Welch's t-test（不要求方差齐性），但效应量解读仍需谨慎",
        )

    if test == "ttest":
        g1 = sub.loc[sub[group_col] == groups[0], value_col]
        g2 = sub.loc[sub[group_col] == groups[1], value_col]
        stat, p = stats.ttest_ind(g1, g2, equal_var=False)
        pooled_std = np.sqrt(((g1.std() ** 2) + (g2.std() ** 2)) / 2)
        d = (g1.mean() - g2.mean()) / pooled_std if pooled_std > 0 else 0
        result.update({
            "method": "Welch's t-test",
            "statistic": round(float(stat), 3),
            "p_value": round(float(p), 4),
            "effect_size": round(float(d), 3),
            "effect_size_name": "Cohen's d",
        })
        qc.add(*check_p_value(p, alpha))
        qc.add(*check_effect_size(d, type_="cohens_d"))

    elif test == "mannwhitney":
        g1 = sub.loc[sub[group_col] == groups[0], value_col]
        g2 = sub.loc[sub[group_col] == groups[1], value_col]
        stat, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        n1, n2 = len(g1), len(g2)
        r = 1 - (2 * stat) / (n1 * n2)
        result.update({
            "method": "Mann-Whitney U",
            "statistic": round(float(stat), 3),
            "p_value": round(float(p), 4),
            "effect_size": round(float(r), 3),
            "effect_size_name": "rank-biserial r",
        })
        qc.add(*check_p_value(p, alpha))
        qc.add(*check_effect_size(r, type_="correlation"))
        qc.add(
            "为何用此检验",
            "info",
            "数据非正态",
            "至少有一组数据偏离正态分布，所以用非参数检验（更稳健）",
            "",
        )

    elif test == "anova":
        samples = [sub.loc[sub[group_col] == g, value_col] for g in groups]
        stat, p = stats.f_oneway(*samples)
        all_vals = sub[value_col]
        ss_between = sum(len(s) * (s.mean() - all_vals.mean()) ** 2 for s in samples)
        ss_total = ((all_vals - all_vals.mean()) ** 2).sum()
        eta2 = ss_between / ss_total if ss_total > 0 else 0
        result.update({
            "method": "One-way ANOVA",
            "statistic": round(float(stat), 3),
            "p_value": round(float(p), 4),
            "effect_size": round(float(eta2), 3),
            "effect_size_name": "eta²",
        })
        qc.add(*check_p_value(p, alpha))
        qc.add(*check_effect_size(eta2, type_="eta_squared"))
        if p < alpha:
            qc.recommend("ANOVA 显著只说明至少两组有差异，需用 posthoc_pairwise() 找出是哪两两组")

    elif test == "kruskal":
        samples = [sub.loc[sub[group_col] == g, value_col] for g in groups]
        stat, p = stats.kruskal(*samples)
        result.update({
            "method": "Kruskal-Wallis",
            "statistic": round(float(stat), 3),
            "p_value": round(float(p), 4),
            "effect_size": None,
            "effect_size_name": None,
        })
        qc.add(*check_p_value(p, alpha))
        qc.add(
            "为何用此检验",
            "info",
            "数据非正态",
            "至少有一组数据偏离正态分布，所以用非参数检验",
            "",
        )

    elif test == "chi2":
        ct = pd.crosstab(sub[value_col], sub[group_col])
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        n = ct.sum().sum()
        v = np.sqrt(chi2 / (n * (min(ct.shape) - 1))) if min(ct.shape) > 1 else 0
        result.update({
            "method": "Chi-square",
            "statistic": round(float(chi2), 3),
            "p_value": round(float(p), 4),
            "effect_size": round(float(v), 3),
            "effect_size_name": "Cramér's V",
            "dof": dof,
            "contingency_table": ct,
        })
        qc.add(*check_p_value(p, alpha))
        qc.add(*check_effect_size(v, type_="cramers_v"))
        qc.add(*check_chi2_expected(expected.tolist()))
    else:
        raise ValueError(f"未知 test: {test}")

    result["significant"] = result["p_value"] < alpha
    sig_str = "显著" if result["significant"] else "不显著"
    es = result.get("effect_size")
    es_name = result.get("effect_size_name")
    es_str = f"，{es_name} = {es}" if es is not None else ""
    result["interpretation"] = f"{result['method']}: {sig_str} (p={result['p_value']}{es_str})"

    # 分组描述（含 N + 比例）
    if is_numeric:
        desc = sub.groupby(group_col)[value_col].agg(["count", "mean", "std", "median"]).round(2)
        desc.columns = ["N", "均值", "标准差", "中位数"]
        desc["占比(%)"] = (desc["N"] / desc["N"].sum() * 100).round(2)
        result["group_summary"] = desc.reset_index()
    else:
        result["group_summary"] = group_n.to_frame("N")

    return {"result": result, "quality_check": qc.to_dict(), "_qc": qc}


def posthoc_pairwise(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    method: str = "tukey",
) -> dict:
    """ANOVA 显著后的两两比较。返回 dict 含 table + 质检。"""
    sub = df[[value_col, group_col]].dropna()
    qc = QualityCheck(analysis_name=f"两两比较 ({method})")

    if method == "tukey":
        try:
            from statsmodels.stats.multicomp import pairwise_tukeyhsd
        except ImportError as e:
            raise ImportError("Tukey HSD 需要 statsmodels：pip install statsmodels") from e
        result = pairwise_tukeyhsd(sub[value_col], sub[group_col])
        table = pd.DataFrame(result.summary().data[1:], columns=result.summary().data[0])
        n_sig = int(table.iloc[:, -1].astype(str).str.contains("True").sum()) if len(table) > 0 else 0
        qc.add(
            "显著对数",
            "info",
            f"{n_sig}/{len(table)}",
            f"在 {len(table)} 个两两比较中，{n_sig} 对显著",
            "",
        )
        return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}

    if method == "bonferroni":
        from scipy import stats as sp_stats
        from itertools import combinations

        groups = sub[group_col].unique()
        pairs = list(combinations(groups, 2))
        n_comparisons = len(pairs)
        rows = []
        for g1, g2 in pairs:
            v1 = sub.loc[sub[group_col] == g1, value_col]
            v2 = sub.loc[sub[group_col] == g2, value_col]
            stat, p = sp_stats.ttest_ind(v1, v2, equal_var=False)
            p_adj = min(p * n_comparisons, 1.0)
            rows.append({
                "group1": g1, "N1": len(v1),
                "group2": g2, "N2": len(v2),
                "mean_diff": round(v1.mean() - v2.mean(), 3),
                "p_raw": round(p, 4),
                "p_bonferroni": round(p_adj, 4),
                "significant": p_adj < 0.05,
            })
        table = pd.DataFrame(rows)
        qc.add(
            "Bonferroni 校正",
            "info",
            f"原始 p × {n_comparisons}",
            f"做了 {n_comparisons} 次比较，p 值已乘 {n_comparisons} 防止假阳性",
            "",
        )
        return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}

    raise ValueError(f"未知 method: {method}")


def proportion_test(
    counts: list[int],
    nobs: list[int],
    alpha: float = 0.05,
) -> dict:
    """两组比例检验。"""
    from statsmodels.stats.proportion import (
        proportions_ztest,
        confint_proportions_2indep,
    )

    stat, p = proportions_ztest(counts, nobs)
    p1, p2 = counts[0] / nobs[0], counts[1] / nobs[1]
    ci_low, ci_high = confint_proportions_2indep(counts[0], nobs[0], counts[1], nobs[1])

    result = {
        "method": "Two-proportion z-test",
        "组1": {"成功N": counts[0], "总N": nobs[0], "比例": round(p1, 4)},
        "组2": {"成功N": counts[1], "总N": nobs[1], "比例": round(p2, 4)},
        "差异": round(p1 - p2, 4),
        "95%CI": (round(ci_low, 4), round(ci_high, 4)),
        "statistic": round(float(stat), 3),
        "p_value": round(float(p), 4),
        "significant": p < alpha,
    }

    qc = QualityCheck(analysis_name="比例检验")
    qc.add(*check_sample_size(min(nobs), context="较小组"))
    qc.add(*check_p_value(p, alpha))
    if min(counts) < 5 or min([nobs[0] - counts[0], nobs[1] - counts[1]]) < 5:
        qc.add(
            "稀有事件",
            "warn",
            "成功/失败数<5",
            "至少一组成功或失败的人数太少，z 检验近似可能不准",
            "考虑用 Fisher 精确检验",
        )

    return {"result": result, "quality_check": qc.to_dict(), "_qc": qc}
