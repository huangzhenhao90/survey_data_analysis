"""
定价研究：Van Westendorp PSM + Gabor-Granger。返回 dict 含质检报告。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .quality_report import QualityCheck, check_sample_size


def van_westendorp_psm(
    df: pd.DataFrame,
    too_cheap_col: str,
    cheap_col: str,
    expensive_col: str,
    too_expensive_col: str,
) -> dict:
    """Van Westendorp PSM。返回 dict 含价格点 + 曲线 + 质检。"""
    sub = (
        df[[too_cheap_col, cheap_col, expensive_col, too_expensive_col]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    n_obs = len(sub)

    qc = QualityCheck(analysis_name="Van Westendorp PSM 定价研究")
    qc.add(*check_sample_size(n_obs, min_n=100, recommended_n=300, context="PSM 推荐"))

    # 数据合理性：too_cheap < cheap < expensive < too_expensive
    invalid = (
        (sub[too_cheap_col] >= sub[cheap_col]) |
        (sub[cheap_col] >= sub[expensive_col]) |
        (sub[expensive_col] >= sub[too_expensive_col])
    )
    n_invalid = int(invalid.sum())
    if n_invalid > 0:
        invalid_pct = n_invalid / n_obs * 100
        if invalid_pct > 10:
            qc.add(
                "数据逻辑",
                "fail",
                f"{n_invalid}/{n_obs} ({round(invalid_pct, 1)}%)",
                "超过 10% 的样本价格逻辑错乱（应满足太便宜<便宜<贵<太贵）",
                "可能问卷顺序问题或受访者乱填，剔除这些样本再分析",
            )
        else:
            qc.add(
                "数据逻辑",
                "warn",
                f"{n_invalid}/{n_obs} ({round(invalid_pct, 1)}%)",
                "少数样本价格逻辑错乱",
                "可剔除后再分析以确保结果稳健",
            )
    else:
        qc.add("数据逻辑", "pass", "全部合理", "所有样本满足太便宜<便宜<贵<太贵", "")

    all_prices = np.unique(sub.values.ravel())
    all_prices.sort()

    rows = []
    for p in all_prices:
        too_cheap_pct = float((sub[too_cheap_col] >= p).mean())
        cheap_pct = float((sub[cheap_col] >= p).mean())
        expensive_pct = float((sub[expensive_col] <= p).mean())
        too_expensive_pct = float((sub[too_expensive_col] <= p).mean())
        rows.append({
            "price": p,
            "too_cheap_N": int((sub[too_cheap_col] >= p).sum()),
            "too_cheap_pct": round(too_cheap_pct * 100, 2),
            "cheap_N": int((sub[cheap_col] >= p).sum()),
            "cheap_pct": round(cheap_pct * 100, 2),
            "expensive_N": int((sub[expensive_col] <= p).sum()),
            "expensive_pct": round(expensive_pct * 100, 2),
            "too_expensive_N": int((sub[too_expensive_col] <= p).sum()),
            "too_expensive_pct": round(too_expensive_pct * 100, 2),
        })
    curves = pd.DataFrame(rows)

    def _intersection(y1, y2, x):
        diff = y1 - y2
        sign_changes = np.where(np.diff(np.sign(diff)))[0]
        if len(sign_changes) == 0:
            return None
        i = sign_changes[0]
        if diff[i + 1] - diff[i] == 0:
            return float(x[i])
        t = -diff[i] / (diff[i + 1] - diff[i])
        return float(x[i] + t * (x[i + 1] - x[i]))

    x = curves["price"].values
    pmc = _intersection(curves["too_cheap_pct"].values, curves["expensive_pct"].values, x)
    pme = _intersection(curves["cheap_pct"].values, curves["too_expensive_pct"].values, x)
    idp = _intersection(curves["cheap_pct"].values, curves["expensive_pct"].values, x)
    opp = _intersection(curves["too_cheap_pct"].values, curves["too_expensive_pct"].values, x)

    # 检查关键交点是否在合理价格区间
    price_min, price_max = float(all_prices[0]), float(all_prices[-1])
    for name, val in [("PMC", pmc), ("PME", pme), ("IDP", idp), ("OPP", opp)]:
        if val is None:
            qc.add(f"{name} 交点", "warn", "未找到", f"{name} 在数据范围内未找到交点", "扩大调研价格范围")
        elif val == price_min or val == price_max:
            qc.add(f"{name} 交点", "warn", f"{round(val, 2)}", f"{name} 落在价格调研边界，结果不可外推", "扩大调研价格范围")

    return {
        "result": {
            "PMC_价格下限": round(pmc, 2) if pmc else None,
            "PME_价格上限": round(pme, 2) if pme else None,
            "IDP_无差异价格": round(idp, 2) if idp else None,
            "OPP_最优价格": round(opp, 2) if opp else None,
            "可接受区间": (round(pmc, 2) if pmc else None, round(pme, 2) if pme else None),
            "n_obs": n_obs,
            "n_invalid": n_invalid,
        },
        "curves": curves,
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def gabor_granger(
    df: pd.DataFrame,
    price_cols: list[str],
    prices: list[float],
) -> dict:
    """Gabor-Granger 价格阶梯。"""
    sub = df[price_cols].apply(pd.to_numeric, errors="coerce")
    n_obs = len(sub)

    qc = QualityCheck(analysis_name="Gabor-Granger 价格阶梯")
    qc.add(*check_sample_size(n_obs, min_n=100, recommended_n=300))

    rows = []
    for col, price in zip(price_cols, prices):
        s = sub[col].dropna()
        n_valid = len(s)
        if s.max() > 1:
            buy = (s >= 4)
        else:
            buy = (s == 1)
        buy_n = int(buy.sum())
        buy_rate = buy_n / n_valid if n_valid > 0 else 0
        rows.append({
            "price": price,
            "N(有效)": n_valid,
            "购买频次": buy_n,
            "buy_pct": round(buy_rate * 100, 2),
            "expected_revenue_per_user": round(price * buy_rate, 2),
        })

    curve = pd.DataFrame(rows).sort_values("price").reset_index(drop=True)

    if len(curve) > 1:
        # 检查需求曲线单调性（价格升 → 购买率降）
        is_monotonic = (curve.sort_values("price")["buy_pct"].diff().dropna() <= 0).all()
        if not is_monotonic:
            qc.add(
                "需求曲线",
                "warn",
                "非单调",
                "存在价格越高购买率反而越高的反常现象，可能是题目顺序效应或样本噪声",
                "检查问卷设计；或对每个价格点独立组样本",
            )
        else:
            qc.add("需求曲线", "pass", "单调下降", "符合经济学预期", "")

    max_rev_idx = curve["expected_revenue_per_user"].idxmax()
    max_dem_idx = curve["buy_pct"].idxmax()

    return {
        "curve": curve,
        "result": {
            "max_revenue_price": float(curve.loc[max_rev_idx, "price"]),
            "max_revenue_per_user": float(curve.loc[max_rev_idx, "expected_revenue_per_user"]),
            "max_demand_price": float(curve.loc[max_dem_idx, "price"]),
            "n_obs": n_obs,
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }
