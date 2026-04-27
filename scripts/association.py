"""
关联规则挖掘（Apriori / FP-Growth）。返回 dict 含质检报告。
"""

from __future__ import annotations

import pandas as pd

from .quality_report import QualityCheck, check_sample_size


def _build_qc(rules: pd.DataFrame, n_transactions: int, min_support: float, name: str) -> QualityCheck:
    qc = QualityCheck(analysis_name=name)
    qc.add(*check_sample_size(n_transactions, min_n=200, recommended_n=1000, context="关联规则"))

    if len(rules) == 0:
        qc.add(
            "规则数",
            "warn",
            "0 条规则",
            f"在当前阈值下未发现关联规则",
            f"降低 min_support（当前 {min_support}）或 min_confidence",
        )
        return qc

    qc.add("规则数", "info", f"{len(rules)} 条", f"发现 {len(rules)} 条满足阈值的规则", "")

    # 提升度检查
    if "提升度" in rules.columns:
        max_lift = float(rules["提升度"].max())
        if max_lift < 1.5:
            qc.add(
                "提升度",
                "warn",
                f"max lift={round(max_lift, 2)}",
                "最大提升度<1.5，关联性不强（提升度=1 表示无关联）",
                "可能这些 item 之间确实没强关联，或样本不够",
            )
        else:
            qc.add(
                "提升度",
                "pass",
                f"max lift={round(max_lift, 2)}",
                f"最强规则提升度{round(max_lift, 2)}（>1.5 算有意义关联）",
                "",
            )

    # 支持度阈值合理性检查
    if "支持度" in rules.columns:
        min_sup_actual = float(rules["支持度"].min())
        if min_sup_actual < 0.01:
            qc.add(
                "稀有规则",
                "warn",
                f"min support={round(min_sup_actual, 4)}",
                "存在支持度<1%的规则，可能是噪声而非真实模式",
                "建议把 min_support 提到 0.02 以上",
            )

    qc.add(
        "指标解读",
        "info",
        "三个指标",
        "支持度=共同出现率；置信度=买A的人买B的比例；提升度>1=正相关，<1=负相关",
        "",
    )
    return qc


def association_rules_apriori(
    df: pd.DataFrame,
    binary_cols: list[str] = None,
    transaction_col: str = None,
    item_col: str = None,
    min_support: float = 0.05,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
) -> dict:
    """关联规则挖掘（Apriori）。返回 dict 含质检。"""
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
    except ImportError as e:
        raise ImportError("关联规则需要 mlxtend：pip install mlxtend") from e

    if binary_cols is not None:
        basket = df[binary_cols].astype(bool)
    elif transaction_col and item_col:
        basket = df.pivot_table(
            index=transaction_col, columns=item_col,
            aggfunc=lambda x: True, fill_value=False,
        )
    else:
        raise ValueError("请提供 binary_cols 或 (transaction_col, item_col)")

    n_transactions = len(basket)
    frequent = apriori(basket, min_support=min_support, use_colnames=True)

    if len(frequent) == 0:
        empty = pd.DataFrame(columns=["前项", "后项", "支持度", "置信度", "提升度"])
        qc = _build_qc(empty, n_transactions, min_support, "关联规则 (Apriori)")
        return {"table": empty, "summary": {"n_transactions": n_transactions}, "quality_check": qc.to_dict(), "_qc": qc}

    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift]

    rules["前项"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(map(str, x))))
    rules["后项"] = rules["consequents"].apply(lambda x: ", ".join(sorted(map(str, x))))
    # 加上每条规则的频次（共同出现的人数）
    rules["共现频次(N)"] = (rules["support"] * n_transactions).round().astype(int)
    rules["前项频次(N)"] = (rules["antecedent support"] * n_transactions).round().astype(int)

    table = (
        rules[["前项", "后项", "共现频次(N)", "前项频次(N)", "support", "confidence", "lift"]]
        .rename(columns={"support": "支持度", "confidence": "置信度", "lift": "提升度"})
        .round(3)
        .sort_values("提升度", ascending=False)
        .reset_index(drop=True)
    )

    qc = _build_qc(table, n_transactions, min_support, "关联规则 (Apriori)")

    return {
        "table": table,
        "summary": {
            "n_transactions": n_transactions,
            "n_rules": len(table),
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def fp_growth_rules(
    df: pd.DataFrame,
    binary_cols: list[str],
    min_support: float = 0.05,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
) -> dict:
    """FP-Growth：比 Apriori 快很多。"""
    try:
        from mlxtend.frequent_patterns import fpgrowth, association_rules
    except ImportError as e:
        raise ImportError("FP-Growth 需要 mlxtend：pip install mlxtend") from e

    basket = df[binary_cols].astype(bool)
    n_transactions = len(basket)
    frequent = fpgrowth(basket, min_support=min_support, use_colnames=True)

    if len(frequent) == 0:
        empty = pd.DataFrame(columns=["前项", "后项", "支持度", "置信度", "提升度"])
        qc = _build_qc(empty, n_transactions, min_support, "关联规则 (FP-Growth)")
        return {"table": empty, "summary": {"n_transactions": n_transactions}, "quality_check": qc.to_dict(), "_qc": qc}

    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift]

    rules["前项"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(map(str, x))))
    rules["后项"] = rules["consequents"].apply(lambda x: ", ".join(sorted(map(str, x))))
    rules["共现频次(N)"] = (rules["support"] * n_transactions).round().astype(int)
    rules["前项频次(N)"] = (rules["antecedent support"] * n_transactions).round().astype(int)

    table = (
        rules[["前项", "后项", "共现频次(N)", "前项频次(N)", "support", "confidence", "lift"]]
        .rename(columns={"support": "支持度", "confidence": "置信度", "lift": "提升度"})
        .round(3)
        .sort_values("提升度", ascending=False)
        .reset_index(drop=True)
    )

    qc = _build_qc(table, n_transactions, min_support, "关联规则 (FP-Growth)")

    return {
        "table": table,
        "summary": {"n_transactions": n_transactions, "n_rules": len(table)},
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }
