"""TURF（覆盖最大化）。返回 dict 含质检报告。"""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from .quality_report import QualityCheck, check_sample_size


def turf_analysis(
    df: pd.DataFrame,
    item_cols: list[str],
    n_select: int = 5,
    method: str = "greedy",
) -> dict:
    """TURF 分析：找 N 个 item 让最多人至少喜欢一个。"""
    basket = df[item_cols].astype(bool)
    n_total = len(basket)
    n_items = len(item_cols)

    qc = QualityCheck(analysis_name=f"TURF (选 {n_select}/{n_items})")
    qc.add(*check_sample_size(n_total, min_n=200, recommended_n=500))

    if n_select >= n_items:
        qc.add(
            "选择数",
            "warn",
            f"选 {n_select} 个 / 共 {n_items} 个",
            "选择数等于或超过 item 总数，TURF 无意义",
            "n_select 应 < item 总数",
        )

    if method == "greedy":
        selected = []
        remaining = list(item_cols)
        covered = pd.Series(False, index=basket.index)
        steps = []

        for _ in range(n_select):
            best_item, best_gain = None, -1
            for item in remaining:
                gain = ((~covered) & basket[item]).sum()
                if gain > best_gain:
                    best_gain, best_item = gain, item
            if best_item is None:
                break
            selected.append(best_item)
            remaining.remove(best_item)
            covered |= basket[best_item]
            steps.append({
                "step": len(selected),
                "item": best_item,
                "新增触达_N": int(best_gain),
                "新增触达_%": round(best_gain / n_total * 100, 2),
                "累计触达_N": int(covered.sum()),
                "累计触达_%": round(covered.sum() / n_total * 100, 2),
            })

        reach_n = int(covered.sum())
        reach_pct = reach_n / n_total * 100
        if covered.sum() > 0:
            freq = float(basket.loc[covered, selected].sum(axis=1).mean())
        else:
            freq = 0

        # 检查最后一个 item 的边际贡献
        if steps and steps[-1]["新增触达_%"] < 1:
            qc.add(
                "边际收益",
                "warn",
                f"第{n_select}项+{steps[-1]['新增触达_%']}%",
                f"加到第 {n_select} 个时增量已经 < 1%，可能选少几个就够了",
                "用 turf_curve() 看完整曲线决定最优 N",
            )

        if reach_pct < 50:
            qc.add(
                "总触达",
                "warn",
                f"{round(reach_pct, 1)}%",
                f"选 {n_select} 个仅触达 {round(reach_pct, 1)}% 的人，覆盖偏低",
                "增加 n_select；或检查 item 是否真的代表用户偏好",
            )
        else:
            qc.add("总触达", "pass", f"{round(reach_pct, 1)}%", f"覆盖 {round(reach_pct, 1)}% 的受访者", "")

        return {
            "best_combination": selected,
            "summary": {
                "reach_N": reach_n,
                "reach_pct": round(reach_pct, 2),
                "frequency": round(freq, 2),
                "n_total": n_total,
            },
            "step_by_step": pd.DataFrame(steps),
            "quality_check": qc.to_dict(),
            "_qc": qc,
        }

    elif method == "exhaustive":
        n_combos = sum(1 for _ in combinations(item_cols, n_select))
        if n_combos > 100000:
            qc.add(
                "组合数",
                "warn",
                f"{n_combos:,}",
                f"穷举 {n_combos:,} 个组合非常慢",
                "用 method='greedy' 改贪心算法",
            )

        best_combo, best_reach = None, -1
        for combo in combinations(item_cols, n_select):
            covered = basket[list(combo)].any(axis=1).sum()
            if covered > best_reach:
                best_reach, best_combo = covered, combo

        if best_combo is None:
            return {"best_combination": [], "summary": {"reach_pct": 0}, "quality_check": qc.to_dict(), "_qc": qc}

        covered = basket[list(best_combo)].any(axis=1)
        freq = (
            float(basket.loc[covered, list(best_combo)].sum(axis=1).mean())
            if covered.sum() > 0 else 0
        )
        return {
            "best_combination": list(best_combo),
            "summary": {
                "reach_N": int(best_reach),
                "reach_pct": round(best_reach / n_total * 100, 2),
                "frequency": round(freq, 2),
                "n_total": n_total,
            },
            "quality_check": qc.to_dict(),
            "_qc": qc,
        }
    raise ValueError(f"未知 method: {method}")


def turf_curve(
    df: pd.DataFrame,
    item_cols: list[str],
    max_n: int | None = None,
) -> dict:
    """TURF 增长曲线。"""
    max_n = max_n or len(item_cols)
    rows = []
    for n in range(1, max_n + 1):
        result = turf_analysis(df, item_cols, n_select=n, method="greedy")
        rows.append({
            "n_items": n,
            "items": ", ".join(result["best_combination"]),
            "reach_N": result["summary"]["reach_N"],
            "reach_%": result["summary"]["reach_pct"],
        })
    table = pd.DataFrame(rows)

    qc = QualityCheck(analysis_name="TURF 触达曲线")

    # 找拐点（边际贡献骤降的位置）
    table["增量(%)"] = table["reach_%"].diff().fillna(table.loc[0, "reach_%"])
    knee = table[table["增量(%)"] < 2].head(1)
    if len(knee) > 0:
        knee_n = int(knee.iloc[0]["n_items"])
        qc.add(
            "拐点",
            "info",
            f"n={knee_n}",
            f"加到第 {knee_n} 个时增量首次跌破 2%，是性价比临界点",
            f"如果对边际收益敏感，建议选 {max(1, knee_n - 1)} 个左右",
        )

    return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}
