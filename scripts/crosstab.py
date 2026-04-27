"""交叉分析与条件筛选。"""

from __future__ import annotations

import pandas as pd


def compute_crosstab(
    df: pd.DataFrame,
    row: str,
    column: str,
    normalize: str | None = None,
    margins: bool = False,
) -> pd.DataFrame:
    """
    交叉表分析。
    normalize: None(频数) / "index"(行%) / "columns"(列%) / "all"(总%)
    """
    table = pd.crosstab(df[row], df[column], normalize=normalize, margins=margins)
    if normalize:
        table = table * 100
    return table


def apply_filter(
    df: pd.DataFrame,
    column: str,
    operator: str,
    value,
) -> pd.DataFrame:
    """
    筛选操作符：
      数值: between, gt, ge, lt, le, eq, neq
      文本: contains, not_contains, eq, neq
      通用: isin, notin, isna, notna
    """
    s = df[column]
    ops = {
        "between": lambda: df[(s >= value[0]) & (s <= value[1])],
        "gt": lambda: df[s > value],
        "ge": lambda: df[s >= value],
        "lt": lambda: df[s < value],
        "le": lambda: df[s <= value],
        "eq": lambda: df[s == value],
        "neq": lambda: df[s != value],
        "contains": lambda: df[s.astype(str).str.contains(value, case=False, na=False)],
        "not_contains": lambda: df[~s.astype(str).str.contains(value, case=False, na=False)],
        "isin": lambda: df[s.isin(value)],
        "notin": lambda: df[~s.isin(value)],
        "isna": lambda: df[s.isna()],
        "notna": lambda: df[s.notna()],
    }
    return ops[operator]()
