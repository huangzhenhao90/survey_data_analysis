"""
频率分析与多选题处理。

每个分析返回 dict：
  {
    "table": DataFrame,        # 频率表
    "summary": dict,           # 关键指标（N、缺失等）
    "quality_check": dict,     # 质检报告
  }
"""

from __future__ import annotations

import pandas as pd

from .quality_report import (
    QualityCheck,
    check_low_freq_categories,
    check_missing_rate,
    check_percentage_sum,
    check_sample_size,
)


def frequency_table(
    series: pd.Series,
    dropna: bool = True,
    top_n: int | None = None,
    is_multi_select: bool = False,
) -> dict:
    """
    生成频率表（含 N + % 双输出 + 质检）。

    参数：
      is_multi_select: 多选题（百分比之和会>100%，跳过 100% 校验）

    返回 dict：
      table: DataFrame[取值, 频次, 总N, 缺失N, 百分比(%), 累计百分比(%)]
      summary: {n_total, n_valid, n_missing, missing_rate, n_unique}
      quality_check: 质检报告
    """
    n_total = len(series)
    values = series.dropna() if dropna else series
    n_valid = len(values)
    n_missing = n_total - n_valid
    missing_rate = n_missing / n_total * 100 if n_total else 0

    freq = values.value_counts()
    if top_n:
        freq = freq.head(top_n)

    table = pd.DataFrame({
        "取值": freq.index.astype(str),
        "频次(N)": freq.values,
        "有效总N": n_valid,
        "缺失N": n_missing,
        "百分比(%)": (freq / n_valid * 100).round(2).values if n_valid else 0,
    })
    table["累计百分比(%)"] = table["百分比(%)"].cumsum().round(2)

    pct_sum = float(table["百分比(%)"].sum())

    # 质检
    qc = QualityCheck(analysis_name=f"频率分析 - {series.name or '未命名'}")
    qc.add(*check_sample_size(n_valid))
    qc.add(*check_missing_rate(missing_rate))
    if not is_multi_select:
        qc.add(*check_percentage_sum(pct_sum, expected=100, context="百分比之和"))
    else:
        qc.add(
            "百分比之和",
            "info",
            f"{round(pct_sum, 2)}%",
            "多选题百分比之和通常>100%，这是正常的（每人可选多项）",
        )
    qc.add(*check_low_freq_categories(dict(zip(freq.index.astype(str), freq.values))))
    qc.extra_info = {"n_unique": int(values.nunique())}

    return {
        "table": table,
        "summary": {
            "n_total": n_total,
            "n_valid": n_valid,
            "n_missing": n_missing,
            "missing_rate(%)": round(missing_rate, 2),
            "n_unique": int(values.nunique()),
            "percentage_sum": round(pct_sum, 2),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,  # 保留对象方便 to_markdown()
    }


def detect_delimiter(
    series: pd.Series,
    candidates: list[str] = None,
) -> str:
    """自动检测多选题分隔符。"""
    candidates = candidates or ["┋", ";", "；", "|", "｜", ",", "，"]
    sample = series.dropna().astype(str).head(100)
    for delim in candidates:
        if sample.str.contains(delim, regex=False).any():
            return delim
    return ";"


def explode_multi(series: pd.Series, sep: str | None = None) -> pd.Series:
    """拆分多选题，sep=None 时自动检测。"""
    if sep is None:
        sep = detect_delimiter(series)
    return series.dropna().astype(str).str.split(sep).explode().str.strip()


def multi_select_frequency(series: pd.Series, sep: str | None = None) -> dict:
    """
    多选题频率分析（基于分隔符拆分）。
    分母 = 受访者人数（不是选项总次数），所以总和会 > 100%。
    """
    n_respondents = series.dropna().shape[0]
    exploded = explode_multi(series, sep)
    freq = exploded.value_counts()

    table = pd.DataFrame({
        "选项": freq.index.astype(str),
        "频次(N)": freq.values,
        "受访者数": n_respondents,
        "选择率(%)": (freq / n_respondents * 100).round(2).values if n_respondents else 0,
    })
    pct_sum = float(table["选择率(%)"].sum())
    avg_per_respondent = pct_sum / 100  # 平均每人选了几项

    qc = QualityCheck(analysis_name=f"多选题分析 - {series.name or '未命名'}")
    qc.add(*check_sample_size(n_respondents))
    qc.add(
        "百分比之和",
        "info",
        f"{round(pct_sum, 2)}%",
        f"多选题分母为人数，平均每人选了 {avg_per_respondent:.2f} 项（这是正常的）",
    )
    qc.add(*check_low_freq_categories(dict(zip(freq.index.astype(str), freq.values))))

    return {
        "table": table,
        "summary": {
            "n_respondents": n_respondents,
            "n_options": len(freq),
            "avg_selections_per_respondent": round(avg_per_respondent, 2),
            "percentage_sum": round(pct_sum, 2),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def aggregate_binary_multi(
    df: pd.DataFrame,
    col_prefix: str,
    col_range: range | list | None = None,
    col_names: list[str] | None = None,
) -> dict:
    """
    聚合二进制编码的多选题（每列 = 0/1）。

    返回 dict（同上结构）。table 含 频次(N) / 受访者数 / 选择率(%)。
    """
    if col_range is None:
        cols = sorted([c for c in df.columns if c.startswith(col_prefix)])
    else:
        cols = [f"{col_prefix}{i}" for i in col_range]
    cols = [c for c in cols if c in df.columns]
    if not cols:
        raise KeyError(f"未找到以 '{col_prefix}' 开头的列，请检查列名")

    n_respondents = len(df)
    rows = []
    for i, col in enumerate(cols):
        count = int(df[col].sum())
        label = col_names[i] if col_names and i < len(col_names) else col
        rows.append({
            "选项": label,
            "频次(N)": count,
            "受访者数": n_respondents,
            "选择率(%)": round(count / n_respondents * 100, 2) if n_respondents else 0,
        })
    table = (
        pd.DataFrame(rows)
        .sort_values("选择率(%)", ascending=False)
        .reset_index(drop=True)
    )
    pct_sum = float(table["选择率(%)"].sum())
    avg_per_respondent = pct_sum / 100

    qc = QualityCheck(analysis_name=f"多选题分析 - {col_prefix}")
    qc.add(*check_sample_size(n_respondents))
    qc.add(
        "百分比之和",
        "info",
        f"{round(pct_sum, 2)}%",
        f"多选题分母为人数，平均每人选了 {avg_per_respondent:.2f} 项",
    )
    qc.add(*check_low_freq_categories(
        dict(zip(table["选项"], table["频次(N)"]))
    ))

    return {
        "table": table,
        "summary": {
            "n_respondents": n_respondents,
            "n_options": len(cols),
            "avg_selections_per_respondent": round(avg_per_respondent, 2),
            "percentage_sum": round(pct_sum, 2),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }
