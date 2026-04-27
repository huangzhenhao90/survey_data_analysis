"""
量表深度分析：李克特、NPS、CSAT、CES、相关性。

每个分析返回 dict：{result/table, summary, quality_check, _qc}。
所有指标同时含 N（样本量）+ % （比例）。
"""

from __future__ import annotations

import pandas as pd

from .quality_report import (
    QualityCheck,
    check_effect_size,
    check_p_value,
    check_sample_size,
)


def likert_analysis(
    df: pd.DataFrame,
    cols: list[str],
    scale_min: int = 1,
    scale_max: int = 5,
    top_n: int = 2,
    bottom_n: int = 2,
) -> dict:
    """
    李克特量表分析（每题一行）。同时输出 N 和 %。

    返回 dict：
      table: DataFrame[题目, N, 缺失N, 均值, 标准差,
                       TopN_count, TopNBox(%), BottomN_count, BottomNBox(%),
                       净推荐(Top-Bottom)]
      summary, quality_check, _qc
    """
    rows = []
    top_threshold = scale_max - top_n + 1
    bottom_threshold = scale_min + bottom_n - 1
    n_total = len(df)

    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        n_valid = len(s)
        n_missing = n_total - n_valid
        if n_valid == 0:
            continue

        top_count = int((s >= top_threshold).sum())
        bottom_count = int((s <= bottom_threshold).sum())
        top_pct = top_count / n_valid * 100
        bottom_pct = bottom_count / n_valid * 100

        rows.append({
            "题目": col,
            "N(有效)": n_valid,
            "缺失N": n_missing,
            "均值": round(s.mean(), 2),
            "标准差": round(s.std(), 2),
            f"Top{top_n}_频次": top_count,
            f"Top{top_n}Box(%)": round(top_pct, 2),
            f"Bottom{bottom_n}_频次": bottom_count,
            f"Bottom{bottom_n}Box(%)": round(bottom_pct, 2),
            "净推荐(Top-Bottom)": round(top_pct - bottom_pct, 2),
        })

    table = pd.DataFrame(rows)

    # 质检
    qc = QualityCheck(analysis_name=f"李克特量表分析 ({len(cols)} 题)")
    if not table.empty:
        min_n = int(table["N(有效)"].min())
        max_missing = int(table["缺失N"].max())
        qc.add(*check_sample_size(min_n, context=f"最少题目 N={min_n}"))
        if n_total:
            max_miss_pct = max_missing / n_total * 100
            if max_miss_pct > 10:
                qc.warn(f"有题目缺失率达 {max_miss_pct:.1f}%，注意是否问卷设计问题")
        # 量表方差检查（标准差<0.3 几乎全选同一档，可能是直线作答）
        low_var = table[table["标准差"] < 0.3]
        if len(low_var) > 0:
            qc.add(
                "量表方差",
                "warn",
                f"{len(low_var)} 题标准差<0.3",
                f"以下题目几乎大家都选同一档：{', '.join(low_var['题目'].tolist())}",
                "可能是直线作答未清洗，或题目区分度差",
            )
        else:
            qc.add("量表方差", "pass", "全部≥0.3", "量表区分度正常", "")

    return {
        "table": table,
        "summary": {
            "n_questions": len(cols),
            "n_total": n_total,
            "scale_range": f"{scale_min}-{scale_max}",
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def nps_analysis(series: pd.Series) -> dict:
    """
    NPS 净推荐值。同时输出 N 和 %。

    返回 dict：
      result: {N有效, 缺失N, 推荐者N, 推荐者%, 被动者N, 被动者%, 贬损者N, 贬损者%, NPS}
      quality_check, _qc
    """
    n_total = len(series)
    s = pd.to_numeric(series, errors="coerce").dropna()
    n_valid = len(s)
    n_missing = n_total - n_valid

    qc = QualityCheck(analysis_name=f"NPS 分析 - {series.name or '未命名'}")

    if n_valid == 0:
        qc.add("样本量", "fail", "N=0", "无有效样本", "")
        return {
            "result": {"N(有效)": 0, "NPS": None},
            "quality_check": qc.to_dict(),
            "_qc": qc,
        }

    promoters = int((s >= 9).sum())
    passives = int(((s >= 7) & (s <= 8)).sum())
    detractors = int((s <= 6).sum())
    nps = (promoters - detractors) / n_valid * 100

    p_pct = promoters / n_valid * 100
    pa_pct = passives / n_valid * 100
    d_pct = detractors / n_valid * 100

    result = {
        "N(有效)": n_valid,
        "缺失N": n_missing,
        "推荐者(9-10)_频次": promoters,
        "推荐者(9-10)%": round(p_pct, 2),
        "被动者(7-8)_频次": passives,
        "被动者(7-8)%": round(pa_pct, 2),
        "贬损者(0-6)_频次": detractors,
        "贬损者(0-6)%": round(d_pct, 2),
        "百分比之和": round(p_pct + pa_pct + d_pct, 2),
        "NPS": round(nps, 2),
    }

    # 质检：NPS 行业标准 N≥100 才稳定
    qc.add(*check_sample_size(n_valid, min_n=100, recommended_n=300, context="NPS 标准"))

    if n_missing > 0 and n_total > 0:
        miss_pct = n_missing / n_total * 100
        if miss_pct > 10:
            qc.add(
                "缺失率",
                "warn",
                f"{round(miss_pct, 1)}%",
                "缺失偏高，注意是不是不满意的人不愿意答题导致 NPS 偏高",
                "",
            )

    # NPS 解读
    if nps >= 50:
        qc.add("NPS 水平", "info", f"NPS={round(nps, 1)}", "极优秀（行业标杆水平）", "")
    elif nps >= 30:
        qc.add("NPS 水平", "info", f"NPS={round(nps, 1)}", "良好", "")
    elif nps >= 0:
        qc.add("NPS 水平", "info", f"NPS={round(nps, 1)}", "及格", "重点改善贬损者反馈")
    else:
        qc.add("NPS 水平", "warn", f"NPS={round(nps, 1)}", "贬损者多于推荐者，存在严重问题", "立刻分析贬损者原因")

    return {"result": result, "quality_check": qc.to_dict(), "_qc": qc}


def nps_by_segment(df: pd.DataFrame, score_col: str, segment_col: str) -> dict:
    """分群 NPS。每个分群独立质检 N≥100。"""
    rows = []
    qc = QualityCheck(analysis_name=f"分群 NPS - 按 {segment_col}")
    small_groups = []

    for seg, sub in df.groupby(segment_col):
        seg_result = nps_analysis(sub[score_col])
        r = seg_result["result"]
        r["分群"] = seg
        rows.append(r)
        if r.get("N(有效)", 0) < 100:
            small_groups.append(f"{seg}(N={r['N(有效)']})")

    table = pd.DataFrame(rows)

    if small_groups:
        qc.add(
            "分群样本量",
            "warn",
            f"{len(small_groups)} 个群 N<100",
            f"以下分群样本量偏小：{', '.join(small_groups)}",
            "NPS 在小样本下波动大，建议合并群或扩样本",
        )
    else:
        qc.add("分群样本量", "pass", "全部 N≥100", "各群样本充足", "")

    return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}


def csat_analysis(
    series: pd.Series,
    scale_max: int = 5,
    satisfied_threshold: int | None = None,
) -> dict:
    """CSAT（客户满意度）。同时输出 N 和 %。"""
    n_total = len(series)
    s = pd.to_numeric(series, errors="coerce").dropna()
    n_valid = len(s)
    n_missing = n_total - n_valid

    qc = QualityCheck(analysis_name=f"CSAT 分析 - {series.name or '未命名'}")

    if n_valid == 0:
        qc.add("样本量", "fail", "N=0", "无有效样本", "")
        return {"result": {"N(有效)": 0, "CSAT(%)": None}, "quality_check": qc.to_dict(), "_qc": qc}

    threshold = satisfied_threshold or (scale_max - 1)
    satisfied = int((s >= threshold).sum())
    csat = satisfied / n_valid * 100

    result = {
        "N(有效)": n_valid,
        "缺失N": n_missing,
        "均值": round(s.mean(), 2),
        "满意阈值(>=)": threshold,
        "满意频次": satisfied,
        "CSAT(%)": round(csat, 2),
    }

    qc.add(*check_sample_size(n_valid))
    return {"result": result, "quality_check": qc.to_dict(), "_qc": qc}


def ces_analysis(series: pd.Series, scale_max: int = 7) -> dict:
    """CES（客户费力度）。"""
    n_total = len(series)
    s = pd.to_numeric(series, errors="coerce").dropna()
    n_valid = len(s)
    n_missing = n_total - n_valid

    qc = QualityCheck(analysis_name=f"CES 分析 - {series.name or '未命名'}")
    if n_valid == 0:
        qc.add("样本量", "fail", "N=0", "无有效样本", "")
        return {"result": {"N(有效)": 0, "CES均值": None}, "quality_check": qc.to_dict(), "_qc": qc}

    easy = int((s <= 3).sum())
    hard = int((s >= 5).sum())
    result = {
        "N(有效)": n_valid,
        "缺失N": n_missing,
        "CES均值": round(s.mean(), 2),
        "省力_频次(<=3)": easy,
        "省力%(<=3)": round(easy / n_valid * 100, 2),
        "费力_频次(>=5)": hard,
        "费力%(>=5)": round(hard / n_valid * 100, 2),
    }
    qc.add(*check_sample_size(n_valid))
    return {"result": result, "quality_check": qc.to_dict(), "_qc": qc}


def correlation_analysis(
    df: pd.DataFrame,
    cols: list[str],
    method: str = "pearson",
) -> dict:
    """
    多列相关矩阵 + p 值。返回 dict 含两个表 + 质检。
    """
    from scipy.stats import pearsonr, spearmanr, kendalltau

    numeric = df[cols].apply(pd.to_numeric, errors="coerce")
    n_pairwise = numeric.dropna().shape[0]  # 完全配对的样本量
    corr = numeric.corr(method=method)

    stat_fn = {"pearson": pearsonr, "spearman": spearmanr, "kendall": kendalltau}[method]
    p_mat = pd.DataFrame(index=cols, columns=cols, dtype=float)
    n_mat = pd.DataFrame(index=cols, columns=cols, dtype=int)
    for i, c1 in enumerate(cols):
        for c2 in cols[i:]:
            if c1 == c2:
                # 对角线：自相关 p=0
                p_mat.loc[c1, c2] = 0.0
                n_mat.loc[c1, c2] = int(numeric[c1].notna().sum())
                continue
            pair = numeric[[c1, c2]].dropna()
            n_pair = len(pair)
            n_mat.loc[c1, c2] = n_pair
            n_mat.loc[c2, c1] = n_pair
            p = None if n_pair < 3 else stat_fn(pair[c1], pair[c2])[1]
            p_mat.loc[c1, c2] = p
            p_mat.loc[c2, c1] = p

    qc = QualityCheck(analysis_name=f"相关分析 ({method})")
    qc.add(*check_sample_size(n_pairwise, context="完全配对样本"))
    if n_pairwise < numeric.shape[0] * 0.7:
        qc.add(
            "样本配对",
            "warn",
            f"{n_pairwise}/{numeric.shape[0]}",
            "因为有变量缺失，能完整配对的样本只有原数据的 70% 不到",
            "考虑是否分别用 pairwise 配对（每对独立计算）",
        )

    return {
        "corr": corr,
        "p_values": p_mat,
        "n_pairwise": n_mat,
        "summary": {"n_pairwise_total": n_pairwise, "method": method},
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def significant_pairs(
    corr_result: dict | pd.DataFrame,
    p_mat: pd.DataFrame | None = None,
    p_threshold: float = 0.05,
    min_corr: float = 0.3,
) -> dict:
    """
    筛出显著且强度足够的相关对。

    支持两种调用方式：
      A. significant_pairs(correlation_analysis 的结果 dict)
      B. significant_pairs(corr_df, p_df) - 兼容旧调用
    """
    if isinstance(corr_result, dict):
        corr = corr_result["corr"]
        p_mat = corr_result["p_values"]
        n_mat = corr_result.get("n_pairwise")
    else:
        corr = corr_result
        n_mat = None

    rows = []
    cols = corr.columns.tolist()
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1:]:
            r = corr.loc[c1, c2]
            p = p_mat.loc[c1, c2]
            if abs(r) >= min_corr and p is not None and p < p_threshold:
                row = {
                    "变量1": c1,
                    "变量2": c2,
                    "相关系数r": round(r, 3),
                    "p值": round(p, 4),
                }
                if n_mat is not None:
                    row["N"] = int(n_mat.loc[c1, c2])
                rows.append(row)

    table = (
        pd.DataFrame(rows).sort_values("相关系数r", key=abs, ascending=False)
        if rows
        else pd.DataFrame(columns=["变量1", "变量2", "相关系数r", "p值"])
    )

    qc = QualityCheck(analysis_name="显著相关对筛选")
    qc.add(
        "筛选阈值",
        "info",
        f"|r|>={min_corr}, p<{p_threshold}",
        f"共找到 {len(table)} 组显著且强度足够的相关",
        "",
    )
    if len(table) > 0:
        max_r = table["相关系数r"].abs().max()
        qc.add(*check_effect_size(max_r, type_="correlation"))

    return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}
