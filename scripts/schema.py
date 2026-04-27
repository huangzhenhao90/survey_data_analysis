"""
数据类型自动识别与归一化（关键前置步骤）。

研究员的问卷数据极其杂乱：同一份问卷里可能混着 0/1 二元、1-5 数值量表、
"非常不满意/不满意/一般/满意/非常满意" 文本量表。后续所有分析都依赖正确识别和转换。

包含：
  - profile_dataframe: 一键体检，给出每列类型 + 建议
  - detect_column_type: 单列类型识别
  - normalize_likert: 文本/数值量表统一归一化为 1-N
  - normalize_binary: 各种二元表达统一为 0/1
  - normalize_yesno_columns: 批量处理是否题
  - auto_recode: 一键自动转换整个 DataFrame
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

# ---------- 量表词典（中英常见） ----------

LIKERT_5_SATISFACTION = {
    "非常不满意": 1, "很不满意": 1, "极不满意": 1,
    "不满意": 2, "比较不满意": 2,
    "一般": 3, "中立": 3, "中性": 3, "说不清": 3, "不确定": 3,
    "满意": 4, "比较满意": 4,
    "非常满意": 5, "很满意": 5, "极满意": 5,
    "very dissatisfied": 1, "dissatisfied": 2, "neutral": 3,
    "satisfied": 4, "very satisfied": 5,
}

LIKERT_5_AGREEMENT = {
    "非常不同意": 1, "很不同意": 1, "强烈反对": 1,
    "不同意": 2, "比较不同意": 2, "反对": 2,
    "中立": 3, "一般": 3, "不确定": 3, "说不清": 3,
    "同意": 4, "比较同意": 4,
    "非常同意": 5, "很同意": 5, "强烈同意": 5,
    "strongly disagree": 1, "disagree": 2,
    "neither agree nor disagree": 3, "neutral": 3,
    "agree": 4, "strongly agree": 5,
}

LIKERT_5_FREQUENCY = {
    "从不": 1, "从未": 1, "很少": 2, "偶尔": 2,
    "有时": 3, "一般": 3, "经常": 4, "总是": 5, "总是这样": 5,
    "never": 1, "rarely": 2, "sometimes": 3, "often": 4, "always": 5,
}

LIKERT_5_IMPORTANCE = {
    "非常不重要": 1, "不重要": 2, "一般": 3, "重要": 4, "非常重要": 5,
    "very unimportant": 1, "unimportant": 2, "neutral": 3,
    "important": 4, "very important": 5,
}

LIKERT_7_AGREEMENT = {
    "非常不同意": 1, "不同意": 2, "比较不同意": 3,
    "中立": 4, "一般": 4,
    "比较同意": 5, "同意": 6, "非常同意": 7,
}

ALL_LIKERT_DICTS = {
    "satisfaction_5": LIKERT_5_SATISFACTION,
    "agreement_5": LIKERT_5_AGREEMENT,
    "frequency_5": LIKERT_5_FREQUENCY,
    "importance_5": LIKERT_5_IMPORTANCE,
    "agreement_7": LIKERT_7_AGREEMENT,
}

YES_VALUES = {"是", "有", "yes", "y", "true", "1", "对", "是的"}
NO_VALUES = {"否", "没有", "无", "no", "n", "false", "0", "不", "不是"}


# ---------- 类型识别 ----------

def detect_column_type(series: pd.Series, sample_size: int = 200) -> dict:
    """
    识别一列的语义类型。

    返回：{
      "type": numeric_continuous / likert_numeric / likert_text / binary_01 /
              binary_yesno / nominal_single / nominal_multi / open_text /
              datetime / id / unknown,
      "scale_min": int (likert),
      "scale_max": int (likert),
      "likert_dict": str (likert_text 时匹配到的词典名),
      "n_unique": int,
      "missing_rate": float,
      "sample_values": list,
      "suggestion": str
    }
    """
    s = series.dropna()
    n_total = len(series)
    n_missing = n_total - len(s)
    missing_rate = round(n_missing / n_total * 100, 2) if n_total else 0
    n_unique = s.nunique()
    sample = s.sample(min(sample_size, len(s)), random_state=0) if len(s) else s

    info = {
        "n_unique": int(n_unique),
        "missing_rate": missing_rate,
        "sample_values": sample.unique()[:5].tolist(),
    }

    # datetime
    if pd.api.types.is_datetime64_any_dtype(s):
        info["type"] = "datetime"
        info["suggestion"] = "时间列，可用于趋势分析"
        return info

    # 全数值
    if pd.api.types.is_numeric_dtype(s):
        unique_vals = sorted(s.unique())
        # 二元 0/1
        if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            info["type"] = "binary_01"
            info["suggestion"] = "0/1 二元变量，可直接用于多选题聚合或回归"
            return info
        # 李克特数值（1-5 / 1-7 / 0-10）
        if (
            n_unique <= 11
            and all(isinstance(v, (int, float)) and v == int(v) for v in unique_vals)
            and min(unique_vals) >= 0
            and max(unique_vals) <= 10
        ):
            info["type"] = "likert_numeric"
            info["scale_min"] = int(min(unique_vals))
            info["scale_max"] = int(max(unique_vals))
            info["suggestion"] = f"{info['scale_min']}-{info['scale_max']} 数值量表，可做李克特/NPS 分析"
            return info
        # ID 列
        if n_unique == len(s):
            info["type"] = "id"
            info["suggestion"] = "唯一值列，可能是 ID，分析时建议剔除"
            return info
        info["type"] = "numeric_continuous"
        info["suggestion"] = "连续数值，可做相关/回归"
        return info

    # 文本类型
    str_sample = sample.astype(str).str.strip().str.lower()
    str_unique = set(str_sample.unique())

    # 二元 是/否
    if str_unique.issubset(YES_VALUES | NO_VALUES) and len(str_unique) <= 4:
        info["type"] = "binary_yesno"
        info["suggestion"] = "是否题，建议用 normalize_binary() 转为 0/1"
        return info

    # 文本李克特
    for dict_name, scale_dict in ALL_LIKERT_DICTS.items():
        scale_keys = {k.lower() for k in scale_dict.keys()}
        if str_unique.issubset(scale_keys) and 3 <= len(str_unique) <= 7:
            info["type"] = "likert_text"
            info["scale_min"] = min(scale_dict.values())
            info["scale_max"] = max(scale_dict.values())
            info["likert_dict"] = dict_name
            info["suggestion"] = (
                f"文本量表（{dict_name}），建议用 normalize_likert() 转为 "
                f"{info['scale_min']}-{info['scale_max']}"
            )
            return info

    # 多选题（含分隔符）
    delimiters = ["┋", ";", "；", "|", "｜", ",", "，"]
    if any(sample.astype(str).str.contains(d, regex=False).any() for d in delimiters):
        info["type"] = "nominal_multi"
        info["suggestion"] = "多选题（含分隔符），用 explode_multi() 处理"
        return info

    # 开放题（长文本）
    avg_len = sample.astype(str).str.len().mean()
    if avg_len > 15 and n_unique / len(s) > 0.5:
        info["type"] = "open_text"
        info["suggestion"] = "开放题，建议用 open-ended-text-analysis skill 处理"
        return info

    # 类别变量
    if n_unique <= 20:
        info["type"] = "nominal_single"
        info["suggestion"] = f"类别变量（{n_unique} 个取值），可做频率/交叉分析"
        return info

    info["type"] = "unknown"
    info["suggestion"] = "类型不明，请人工检查"
    return info


def profile_dataframe(df: pd.DataFrame, sample_size: int = 200) -> pd.DataFrame:
    """
    一键体检：每列识别类型并给出建议。

    返回：DataFrame[列名, 类型, 唯一值数, 缺失率(%), 量表区间, 样本, 建议]
    """
    rows = []
    for col in df.columns:
        info = detect_column_type(df[col], sample_size=sample_size)
        scale = (
            f"{info.get('scale_min')}-{info.get('scale_max')}"
            if "scale_min" in info
            else ""
        )
        rows.append(
            {
                "列名": col,
                "类型": info["type"],
                "唯一值数": info["n_unique"],
                "缺失率(%)": info["missing_rate"],
                "量表区间": scale,
                "样本值": str(info["sample_values"][:3]),
                "建议": info["suggestion"],
            }
        )
    return pd.DataFrame(rows)


# ---------- 归一化 ----------

def normalize_likert(
    series: pd.Series,
    scale_dict: dict | str = "auto",
    custom_dict: dict | None = None,
) -> pd.Series:
    """
    把文本量表转为数值量表。

    参数：
      scale_dict:
        - "auto": 自动从内置词典中匹配
        - 字符串名（"satisfaction_5" 等）: 使用指定词典
        - dict: 自定义映射 {"非常不满意": 1, ...}
      custom_dict: 等价于 scale_dict=dict

    返回：转换后的数值 Series（无法匹配的为 NaN）
    """
    if custom_dict is not None:
        mapping = custom_dict
    elif isinstance(scale_dict, dict):
        mapping = scale_dict
    elif scale_dict == "auto":
        # 尝试匹配最佳词典
        s_lower = series.dropna().astype(str).str.strip().str.lower()
        unique = set(s_lower.unique())
        best_name, best_match = None, 0
        for name, d in ALL_LIKERT_DICTS.items():
            keys = {k.lower() for k in d.keys()}
            match = len(unique & keys) / max(len(unique), 1)
            if match > best_match:
                best_match, best_name = match, name
        if best_match < 0.5:
            raise ValueError(f"无法自动匹配量表词典，唯一值: {unique}")
        mapping = ALL_LIKERT_DICTS[best_name]
    elif scale_dict in ALL_LIKERT_DICTS:
        mapping = ALL_LIKERT_DICTS[scale_dict]
    else:
        raise ValueError(f"未知的 scale_dict: {scale_dict}")

    # 大小写不敏感
    lower_map = {k.lower(): v for k, v in mapping.items()}
    return series.astype(str).str.strip().str.lower().map(lower_map)


def normalize_binary(
    series: pd.Series,
    yes_values: set[str] | None = None,
    no_values: set[str] | None = None,
) -> pd.Series:
    """
    把各种二元表达统一为 0/1（无法识别的为 NaN）。

    支持："是/否"、"Yes/No"、"有/没有"、"True/False"、"1/0" 等。
    """
    yes_set = {v.lower() for v in (yes_values or YES_VALUES)}
    no_set = {v.lower() for v in (no_values or NO_VALUES)}

    def _map(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip().lower()
        if s in yes_set:
            return 1
        if s in no_set:
            return 0
        return np.nan

    return series.map(_map)


def normalize_yesno_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """批量把多列是否题转为 0/1。返回新 DataFrame。"""
    out = df.copy()
    for col in columns:
        out[col] = normalize_binary(out[col])
    return out


def auto_recode(df: pd.DataFrame, profile: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """
    一键自动识别 + 转换：
      - 文本量表 → 数值
      - 是/否 → 0/1
      - 其他保持原样

    返回：(新 DataFrame, 转换日志 dict)
    """
    if profile is None:
        profile = profile_dataframe(df)

    out = df.copy()
    log = {"likert_text_converted": [], "binary_yesno_converted": [], "skipped": []}

    for _, row in profile.iterrows():
        col = row["列名"]
        col_type = row["类型"]
        if col_type == "likert_text":
            try:
                out[col] = normalize_likert(out[col], scale_dict="auto")
                log["likert_text_converted"].append(col)
            except ValueError:
                log["skipped"].append((col, "无法匹配量表词典"))
        elif col_type == "binary_yesno":
            out[col] = normalize_binary(out[col])
            log["binary_yesno_converted"].append(col)

    return out, log
