"""品牌健康度。返回 dict 含质检报告。"""

from __future__ import annotations

import pandas as pd

from .quality_report import QualityCheck, check_sample_size


def brand_funnel(
    df: pd.DataFrame,
    stages: dict,
    brand_col: str = None,
) -> dict:
    """品牌漏斗。"""
    qc = QualityCheck(analysis_name=f"品牌漏斗 ({len(stages)} 阶段)")

    def _calc_funnel(sub: pd.DataFrame) -> tuple[pd.DataFrame, list]:
        n_total = len(sub)
        rows = []
        prev = None
        big_drops = []
        for stage_name, col in stages.items():
            count = int((sub[col] == 1).sum())
            pct = round(count / n_total * 100, 2) if n_total > 0 else 0
            conv = round(count / prev * 100, 2) if prev else 100.0
            rows.append({
                "阶段": stage_name,
                "人数(N)": count,
                "占总样本(%)": pct,
                "转化率(%)": conv,
            })
            if prev is not None and conv < 50:
                big_drops.append(f"{stage_name}({conv}%)")
            prev = count if count > 0 else prev
        return pd.DataFrame(rows), big_drops

    if brand_col is None:
        n_total = len(df)
        qc.add(*check_sample_size(n_total))
        table, big_drops = _calc_funnel(df)
        if big_drops:
            qc.add(
                "断层环节",
                "warn",
                f"{len(big_drops)} 处转化<50%",
                f"以下环节流失严重：{', '.join(big_drops)}",
                "重点优化这些环节",
            )
        return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}

    parts = []
    all_drops = []
    small_brands = []
    for brand, sub in df.groupby(brand_col):
        if len(sub) < 30:
            small_brands.append(f"{brand}(N={len(sub)})")
        funnel, drops = _calc_funnel(sub)
        funnel["品牌"] = brand
        parts.append(funnel)
        if drops:
            all_drops.extend([f"{brand}-{d}" for d in drops])

    table = pd.concat(parts, ignore_index=True)

    if small_brands:
        qc.add(
            "品牌样本量",
            "warn",
            f"{len(small_brands)} 品牌 N<30",
            f"以下品牌样本太少：{', '.join(small_brands)}",
            "结论仅供参考，不要做品牌间对比",
        )
    if all_drops:
        qc.add("流失环节", "info", f"{len(all_drops)} 处", f"流失严重的品牌-环节：{', '.join(all_drops[:5])}", "")

    return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}


def brand_equity_index(
    df: pd.DataFrame,
    attribute_cols: list[str],
    weights: list[float] = None,
    scale_max: int = 5,
) -> dict:
    """品牌力综合指数。"""
    sub = df[attribute_cols].apply(pd.to_numeric, errors="coerce")
    n_obs = sub.dropna().shape[0]
    means = sub.mean()

    qc = QualityCheck(analysis_name="品牌力指数")
    qc.add(*check_sample_size(n_obs))

    if weights is None:
        weights = [1.0] * len(attribute_cols)
    weights = [w / sum(weights) for w in weights]

    weighted = sum(m * w for m, w in zip(means, weights))
    bei = (weighted / scale_max) * 100

    if bei < 50:
        qc.add("品牌力", "warn", f"BEI={round(bei, 1)}", "品牌力偏低（<50/100）", "重点改善低分属性")
    elif bei < 70:
        qc.add("品牌力", "pass", f"BEI={round(bei, 1)}", "品牌力中等", "")
    else:
        qc.add("品牌力", "pass", f"BEI={round(bei, 1)}", "品牌力较强", "")

    # 找最低分属性
    weakest = means.idxmin()
    qc.add(
        "最弱属性",
        "info",
        f"{weakest} ({round(means[weakest], 2)}/{scale_max})",
        f"「{weakest}」得分最低，是改进重点",
        "",
    )

    return {
        "result": {
            "attribute_means": means.round(2).to_dict(),
            "weights_used": dict(zip(attribute_cols, [round(w, 3) for w in weights])),
            "brand_equity_index": round(float(bei), 2),
            "n_obs": n_obs,
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def brand_image_compare(
    df: pd.DataFrame,
    brand_col: str,
    attribute_cols: list[str],
) -> dict:
    """品牌画像对比。"""
    table = df.groupby(brand_col)[attribute_cols].mean().round(2)
    sample_sizes = df.groupby(brand_col).size()
    table.insert(0, "N", sample_sizes)

    qc = QualityCheck(analysis_name="品牌画像对比")
    small = sample_sizes[sample_sizes < 30]
    if len(small) > 0:
        qc.add(
            "品牌样本量",
            "warn",
            f"{len(small)} 品牌 N<30",
            f"以下品牌样本太少，对比结果可能不稳：{', '.join(small.index.astype(str))}",
            "扩充小样本品牌数据，或合并相近品牌",
        )
    else:
        qc.add("品牌样本量", "pass", "全部 N≥30", "各品牌样本量充足，可靠对比", "")

    return {"table": table.reset_index(), "quality_check": qc.to_dict(), "_qc": qc}
