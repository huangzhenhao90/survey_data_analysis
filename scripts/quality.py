"""
样本质量把控：速答 / 直线作答 / 低质量开放题检测。
"""

from __future__ import annotations

import re

import pandas as pd


def detect_speeders(
    df: pd.DataFrame,
    duration_col: str,
    min_seconds: float | None = None,
    median_fraction: float = 1 / 3,
) -> tuple[pd.DataFrame, dict]:
    """
    检测作答过快的样本。

    参数：
      duration_col: 作答时长列名（单位：秒）
      min_seconds: 绝对阈值，低于此秒数判为速答（可选）
      median_fraction: 相对阈值，低于中位数的此比例判为速答

    返回：(speeder_df, info)
    """
    durations = pd.to_numeric(df[duration_col], errors="coerce").dropna()
    median = durations.median()
    rel_threshold = median * median_fraction
    threshold = max(min_seconds, rel_threshold) if min_seconds else rel_threshold

    speeders = df[pd.to_numeric(df[duration_col], errors="coerce") < threshold]
    info = {
        "中位时长(秒)": float(median),
        "速答阈值(秒)": float(threshold),
        "速答样本数": len(speeders),
        "占比(%)": round(len(speeders) / len(df) * 100, 2),
    }
    return speeders, info


def detect_straightlining(
    df: pd.DataFrame,
    matrix_cols: list[str],
    threshold: float = 1.0,
) -> pd.DataFrame:
    """
    检测矩阵量表题的直线作答（所有题目选同一个答案）。

    参数：
      matrix_cols: 同一套矩阵题的列名列表（至少 4 题才有意义）
      threshold: 相同答案占比阈值。1.0 表示全部相同；0.9 可放宽

    返回：直线作答样本 DataFrame（带 _straightline_ratio 列）
    """

    def same_ratio(row):
        vals = row[matrix_cols].dropna()
        if len(vals) < 2:
            return 0
        return vals.value_counts().iloc[0] / len(vals)

    df = df.copy()
    df["_straightline_ratio"] = df.apply(same_ratio, axis=1)
    return df[df["_straightline_ratio"] >= threshold]


def detect_low_effort_text(
    series: pd.Series,
    min_length: int = 5,
    check_gibberish: bool = True,
) -> list:
    """
    检测开放题低质量回答。规则：
      - 字数过少（"好"、"没有"）
      - 纯数字或纯符号
      - 单字符高重复（"哈哈哈哈哈"）

    返回：低质量样本索引列表
    """
    bad_indices = []
    for idx, text in series.dropna().items():
        text = str(text).strip()
        if len(text) < min_length:
            bad_indices.append(idx)
            continue
        if check_gibberish:
            if re.fullmatch(r"[0-9\W_]+", text):
                bad_indices.append(idx)
                continue
            if (
                len(text) >= 3
                and max(text.count(c) for c in set(text)) / len(text) > 0.7
            ):
                bad_indices.append(idx)
    return bad_indices


def quality_cleanse(
    df: pd.DataFrame,
    duration_col: str | None = None,
    matrix_cols: list[str] | None = None,
    open_col: str | None = None,
    min_seconds: float = 10,
    straightline_threshold: float = 1.0,
    min_text_length: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """
    一键综合质量检测，返回清洗后 df 和清洗日志。

    返回：(clean_df, log)
    """
    log = {"原始样本数": len(df), "剔除明细": {}}
    exclude_idx: set = set()

    if duration_col and duration_col in df.columns:
        speeders, info = detect_speeders(df, duration_col, min_seconds=min_seconds)
        exclude_idx |= set(speeders.index)
        log["剔除明细"]["速答"] = info

    if matrix_cols:
        sl = detect_straightlining(df, matrix_cols, threshold=straightline_threshold)
        exclude_idx |= set(sl.index)
        log["剔除明细"]["直线作答"] = {
            "样本数": len(sl),
            "阈值": straightline_threshold,
        }

    if open_col and open_col in df.columns:
        bad = detect_low_effort_text(df[open_col], min_length=min_text_length)
        exclude_idx |= set(bad)
        log["剔除明细"]["低质量开放题"] = {"样本数": len(bad)}

    clean_df = df.drop(index=list(exclude_idx)).reset_index(drop=True)
    log["最终有效样本"] = len(clean_df)
    log["剔除率(%)"] = round((len(df) - len(clean_df)) / len(df) * 100, 2)
    return clean_df, log
