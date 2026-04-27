"""
因子分析（EFA）/ PCA / Cronbach's α。返回 dict 含质检报告。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .quality_report import QualityCheck, check_sample_size


def cronbach_alpha(df: pd.DataFrame, items: list[str]) -> dict:
    """
    Cronbach's α 信度系数。返回 dict：
      result: {alpha, n_items, n_obs, item_total_correlations}
      quality_check
    """
    sub = df[items].apply(pd.to_numeric, errors="coerce").dropna()
    k = len(items)
    n_obs = len(sub)

    qc = QualityCheck(analysis_name=f"Cronbach's α 信度 ({k} 题)")

    if k < 2:
        qc.add("题目数", "fail", f"k={k}", "至少需要 2 个 item 才能算 α", "")
        return {"result": None, "quality_check": qc.to_dict(), "_qc": qc}

    qc.add(*check_sample_size(n_obs, min_n=50, recommended_n=200))

    item_var = sub.var(axis=0, ddof=1).sum()
    total_var = sub.sum(axis=1).var(ddof=1)
    alpha = (k / (k - 1)) * (1 - item_var / total_var) if total_var > 0 else 0

    total = sub.sum(axis=1)
    item_total = {}
    for col in items:
        rest = total - sub[col]
        r = float(sub[col].corr(rest))
        item_total[col] = round(r, 3)

    # α 解读
    if alpha < 0.6:
        qc.add(
            "α 系数",
            "fail",
            f"α={round(alpha, 3)}",
            f"信度低（<0.6），这几道题不像是测同一个东西",
            "检查题目内容；可剔除低相关题（item-total<0.3）",
        )
    elif alpha < 0.7:
        qc.add(
            "α 系数",
            "warn",
            f"α={round(alpha, 3)}",
            "信度勉强可接受（0.6-0.7），用于探索性研究 OK，写论文偏低",
            "尝试剔除 item-total 最低的题看 α 是否提升",
        )
    elif alpha < 0.9:
        qc.add(
            "α 系数",
            "pass",
            f"α={round(alpha, 3)}",
            "信度良好（0.7-0.9），题目内部一致性好",
            "",
        )
    else:
        qc.add(
            "α 系数",
            "warn",
            f"α={round(alpha, 3)}",
            "α>0.9 看起来很高，但可能题目过度重复（互相重述）",
            "考虑删除冗余题，保留更精简的量表",
        )

    # item-total 相关检查
    low_items = {k_: v for k_, v in item_total.items() if v < 0.3}
    if low_items:
        qc.add(
            "题项关联",
            "warn",
            f"{len(low_items)} 题低关联",
            f"以下题与总分相关<0.3：{', '.join(low_items.keys())}",
            "考虑剔除这些题",
        )

    return {
        "result": {
            "alpha": round(float(alpha), 3),
            "n_items": k,
            "n_obs": n_obs,
            "item_total_correlations": item_total,
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def pca_analysis(
    df: pd.DataFrame,
    features: list[str],
    n_components: int | None = None,
    standardize: bool = True,
) -> dict:
    """主成分分析。"""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sub = df[features].apply(pd.to_numeric, errors="coerce").dropna()
    n_obs = len(sub)
    X = StandardScaler().fit_transform(sub) if standardize else sub.values

    qc = QualityCheck(analysis_name=f"PCA ({len(features)} 变量)")
    qc.add(*check_sample_size(n_obs, min_n=max(50, len(features) * 5)))

    full_pca = PCA().fit(X)
    cumvar = np.cumsum(full_pca.explained_variance_ratio_)
    if n_components is None:
        n_components = int(np.argmax(cumvar >= 0.8) + 1)
        qc.add(
            "成分数选择",
            "info",
            f"k={n_components}",
            f"自动选择能解释 80% 方差的最少成分数",
            "",
        )

    pca = PCA(n_components=n_components).fit(X)
    cum_var_pct = float(cumvar[n_components - 1] * 100)

    if cum_var_pct < 60:
        qc.add(
            "解释方差",
            "warn",
            f"{round(cum_var_pct, 1)}%",
            f"前 {n_components} 个成分只解释 {round(cum_var_pct, 1)}% 的方差，信息损失偏大",
            "增加成分数，或考虑变量之间是否真的有共同结构",
        )
    else:
        qc.add(
            "解释方差",
            "pass",
            f"{round(cum_var_pct, 1)}%",
            f"前 {n_components} 个成分解释了 {round(cum_var_pct, 1)}% 的方差",
            "",
        )

    scores = pd.DataFrame(
        pca.transform(X),
        columns=[f"PC{i+1}" for i in range(n_components)],
        index=sub.index,
    )
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f"PC{i+1}" for i in range(n_components)],
        index=features,
    ).round(3)

    return {
        "loadings": loadings,
        "scores": scores,
        "summary": {
            "n_obs": n_obs,
            "n_components": n_components,
            "explained_variance_ratio": pca.explained_variance_ratio_.round(3).tolist(),
            "cumulative_variance_pct": round(cum_var_pct, 2),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def factor_analysis_efa(
    df: pd.DataFrame,
    items: list[str],
    n_factors: int | None = None,
    rotation: str = "varimax",
) -> dict:
    """探索性因子分析 EFA。"""
    try:
        from factor_analyzer import FactorAnalyzer, calculate_kmo
        from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity
    except ImportError as e:
        raise ImportError("EFA 需要 factor-analyzer：pip install factor-analyzer") from e

    sub = df[items].apply(pd.to_numeric, errors="coerce").dropna()
    n_obs = len(sub)

    qc = QualityCheck(analysis_name=f"EFA ({len(items)} 题)")
    qc.add(*check_sample_size(n_obs, min_n=max(100, len(items) * 5), context="EFA 推荐"))

    # KMO 检验（>=0.6 才适合做 EFA）
    kmo_all, kmo_model = calculate_kmo(sub)
    kmo = float(kmo_model)
    if kmo < 0.6:
        qc.add(
            "KMO 适合性",
            "fail",
            f"KMO={round(kmo, 3)}",
            "KMO<0.6 表示数据不适合做因子分析（变量间共同方差不足）",
            "题目可能各测各的，不存在潜在因子结构",
        )
    elif kmo < 0.7:
        qc.add(
            "KMO 适合性",
            "warn",
            f"KMO={round(kmo, 3)}",
            "KMO 介于 0.6-0.7，勉强可做因子分析",
            "建议达到 0.7 以上",
        )
    else:
        qc.add(
            "KMO 适合性",
            "pass",
            f"KMO={round(kmo, 3)}",
            f"KMO≥0.7，适合做因子分析",
            "",
        )

    # Bartlett 球形度
    chi2, p_value = calculate_bartlett_sphericity(sub)
    if p_value < 0.05:
        qc.add(
            "Bartlett 球形度",
            "pass",
            f"p={round(p_value, 4)}",
            "p<0.05，变量间存在相关，适合因子分析",
            "",
        )
    else:
        qc.add(
            "Bartlett 球形度",
            "fail",
            f"p={round(p_value, 4)}",
            "p≥0.05，变量间相关不显著，不适合因子分析",
            "",
        )

    if n_factors is None:
        fa_full = FactorAnalyzer(rotation=None, n_factors=len(items))
        fa_full.fit(sub)
        eigenvalues, _ = fa_full.get_eigenvalues()
        n_factors = max(1, int((eigenvalues >= 1).sum()))
        qc.add(
            "因子数选择",
            "info",
            f"k={n_factors}",
            f"按 Kaiser 准则（特征值≥1）自动确定 {n_factors} 个因子",
            "也可结合碎石图、平行分析法判断",
        )

    fa = FactorAnalyzer(rotation=rotation, n_factors=n_factors)
    fa.fit(sub)

    loadings = pd.DataFrame(
        fa.loadings_,
        columns=[f"F{i+1}" for i in range(n_factors)],
        index=items,
    ).round(3)
    communalities = dict(zip(items, fa.get_communalities().round(3)))
    var_explained = fa.get_factor_variance()
    cum_var = float(var_explained[2][-1])

    if cum_var < 0.5:
        qc.add(
            "累计方差",
            "warn",
            f"{round(cum_var * 100, 1)}%",
            f"{n_factors} 个因子只解释 {round(cum_var * 100, 1)}% 的方差，偏低",
            "增加因子数，或检查题目是否真的有共同结构",
        )
    else:
        qc.add(
            "累计方差",
            "pass",
            f"{round(cum_var * 100, 1)}%",
            f"{n_factors} 个因子解释了 {round(cum_var * 100, 1)}% 的方差",
            "",
        )

    # 共同度低的题（<0.3 表示该题与所有因子关联弱）
    low_comm = {k: v for k, v in communalities.items() if v < 0.3}
    if low_comm:
        qc.add(
            "题项共同度",
            "warn",
            f"{len(low_comm)} 题<0.3",
            f"以下题与所有因子关联弱：{', '.join(low_comm.keys())}",
            "可能是孤立题，考虑剔除",
        )

    return {
        "loadings": loadings,
        "communalities": communalities,
        "summary": {
            "n_obs": n_obs,
            "n_factors": n_factors,
            "kmo": round(kmo, 3),
            "bartlett_p": round(float(p_value), 4),
            "eigenvalues": fa.get_eigenvalues()[0].round(3).tolist(),
            "variance_explained_cumulative": round(cum_var, 3),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }
