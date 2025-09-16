"""Utility helpers shared across the Streamlit survey data application."""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _read_csv_bytes(
    data: bytes,
    encoding: str = "utf-8",
    sep: str = ",",
    decimal: str = ".",
    na_values: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Internal cached CSV reader.

    The function is cached by Streamlit, therefore it must receive hashable
    arguments only. Reading from bytes keeps the state independent from the
    uploaded file object itself and avoids re-parsing the CSV on every
    interaction.
    """

    buffer = io.BytesIO(data)
    return pd.read_csv(
        buffer,
        encoding=encoding,
        sep=sep,
        decimal=decimal,
        na_values=na_values,
        **kwargs,
    )


def load_csv(
    uploaded_file: "st.runtime.uploaded_file_manager.UploadedFile",
    *,
    encodings: Sequence[str] = ("utf-8", "utf-8-sig", "gbk"),
    sep: str = ",",
    decimal: str = ".",
    na_values: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Load a CSV from a Streamlit ``UploadedFile`` with robust encoding fallbacks."""

    if uploaded_file is None:
        raise ValueError("未提供上传文件。")

    data = uploaded_file.getvalue()
    last_error: Optional[Exception] = None

    for encoding in encodings:
        try:
            return _read_csv_bytes(
                data,
                encoding=encoding,
                sep=sep,
                decimal=decimal,
                na_values=na_values,
                **kwargs,
            )
        except UnicodeDecodeError as error:  # pragma: no cover - streamlit UI
            last_error = error

    if last_error is not None:
        raise UnicodeDecodeError(
            "csv",
            data,
            0,
            0,
            "无法使用以下编码解析文件：" + ", ".join(encodings),
        ) from last_error

    raise RuntimeError("解析 CSV 文件失败。")


def dataframe_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact overview (dtype, missing values, sample) for columns."""

    overview_rows = []
    for column in df.columns:
        series = df[column]
        non_null_sample = series.dropna().astype(str).unique()[:3]
        overview_rows.append(
            {
                "列名": column,
                "数据类型": str(series.dtype),
                "缺失值数量": int(series.isna().sum()),
                "唯一值数量": int(series.nunique(dropna=True)),
                "示例值": "、".join(non_null_sample) if len(non_null_sample) > 0 else "-",
            }
        )

    return pd.DataFrame(overview_rows)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate extended descriptive statistics for numeric columns."""

    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return pd.DataFrame(
            columns=["列名", "均值", "标准差", "最小值", "25%", "50%", "75%", "最大值"]
        )

    summary = numeric_df.describe().transpose()
    summary.reset_index(inplace=True)
    summary.rename(columns={"index": "列名", "std": "标准差", "mean": "均值"}, inplace=True)
    return summary[["列名", "均值", "标准差", "min", "25%", "50%", "75%", "max"]]


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------


def detect_column_type(series: pd.Series) -> str:
    """Return a simplified data type label used by the filtering UI."""

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "text"


def to_datetime(value: Any) -> Optional[pd.Timestamp]:
    """Convert value to ``pd.Timestamp`` when possible."""

    if value is None or value == "":
        return None
    if isinstance(value, pd.Timestamp):
        return value
    if isinstance(value, datetime):
        return pd.Timestamp(value)
    if isinstance(value, date):
        return pd.Timestamp(datetime.combine(value, datetime.min.time()))
    try:
        return pd.to_datetime(value)
    except (ValueError, TypeError):  # pragma: no cover - defensive
        return None


def to_numeric(value: Any) -> Optional[float]:
    """Convert value to ``float`` when possible."""

    if value is None or value == "":
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def parse_collection(value: Any) -> List[str]:
    """Parse comma/semicolon separated user input to a list of strings."""

    if value is None:
        return []

    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]

    tokens = [token.strip() for token in str(value).replace("；", ";").split(";")]
    items: List[str] = []
    for token in tokens:
        if not token:
            continue
        if "," in token:
            items.extend(part.strip() for part in token.split(",") if part.strip())
        else:
            items.append(token)
    return items


@dataclass
class FilterCondition:
    column: str
    operator: str
    value: Any
    column_type: str


def apply_filters(df: pd.DataFrame, conditions: Sequence[FilterCondition]) -> pd.DataFrame:
    """Apply filtering conditions sequentially and return a new DataFrame."""

    filtered = df.copy()
    for condition in conditions:
        column = condition.column
        operator = condition.operator
        value = condition.value
        column_type = condition.column_type

        if column not in filtered.columns:
            continue

        series = filtered[column]

        if operator == "skip":
            continue

        if operator == "isna":
            filtered = filtered[series.isna()]
            continue
        if operator == "notna":
            filtered = filtered[series.notna()]
            continue

        if column_type == "numeric":
            series = pd.to_numeric(series, errors="coerce")
        elif column_type == "datetime":
            series = pd.to_datetime(series, errors="coerce")

        if operator in {"between", "not_between"}:
            lower, upper = value if isinstance(value, (list, tuple)) else (None, None)
            lower_value = to_numeric(lower) if column_type == "numeric" else to_datetime(lower)
            upper_value = to_numeric(upper) if column_type == "numeric" else to_datetime(upper)

            mask = pd.Series(True, index=series.index)
            if lower_value is not None:
                mask &= series >= lower_value
            if upper_value is not None:
                mask &= series <= upper_value

            filtered = filtered[~mask] if operator == "not_between" else filtered[mask]
            continue

        if operator in {"gt", "ge", "lt", "le"}:
            compare_value = (
                to_numeric(value) if column_type == "numeric" else to_datetime(value)
            )
            if compare_value is None:
                continue
            if operator == "gt":
                filtered = filtered[series > compare_value]
            elif operator == "ge":
                filtered = filtered[series >= compare_value]
            elif operator == "lt":
                filtered = filtered[series < compare_value]
            else:
                filtered = filtered[series <= compare_value]
            continue

        if operator in {"eq", "neq"}:
            compare_value: Any
            if column_type == "numeric":
                compare_value = to_numeric(value)
            elif column_type == "datetime":
                compare_value = to_datetime(value)
            else:
                compare_value = value

            if compare_value is None:
                continue

            if column_type == "text":
                mask = series.astype(str) == str(compare_value)
            else:
                mask = series == compare_value

            filtered = filtered[~mask] if operator == "neq" else filtered[mask]
            continue

        if operator in {"contains", "not_contains"}:
            if column_type != "text":
                series = series.astype(str)
            keyword = str(value).strip()
            mask = series.astype(str).str.contains(keyword, case=False, na=False)
            filtered = filtered[~mask] if operator == "not_contains" else filtered[mask]
            continue

        if operator in {"isin", "notin"}:
            candidates = parse_collection(value)
            if column_type == "numeric":
                candidates_numeric = [to_numeric(item) for item in candidates]
                candidates = [item for item in candidates_numeric if item is not None]
            elif column_type == "datetime":
                candidates_datetime = [to_datetime(item) for item in candidates]
                candidates = [item for item in candidates_datetime if item is not None]
            mask = series.isin(candidates)
            filtered = filtered[~mask] if operator == "notin" else filtered[mask]
            continue

    return filtered


# ---------------------------------------------------------------------------
# Frequency helpers
# ---------------------------------------------------------------------------


def frequency_table(
    series: pd.Series,
    *,
    dropna: bool = True,
    normalize: bool = True,
    decimals: int = 2,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """Return a frequency/percentage table for the provided series."""

    values = series.dropna() if dropna else series
    freq = values.value_counts()
    if top_n is not None:
        freq = freq.head(top_n)

    total = len(values)
    if total == 0:
        return pd.DataFrame(columns=["取值", "频次", "百分比(%)"])

    percent = (freq / total * 100).round(decimals) if normalize else pd.Series([np.nan] * len(freq))

    result = pd.DataFrame({"取值": freq.index.astype(str), "频次": freq.values})
    if normalize:
        result["百分比(%)"] = percent.values
    return result


def explode_delimited_series(series: pd.Series, delimiter: str = ";") -> pd.Series:
    """Split a delimited multi-select column into a long-form series."""

    cleaned = series.dropna().astype(str)
    exploded = cleaned.str.split(delimiter).explode()
    return exploded.str.strip().replace("", np.nan).dropna()


def booleanize(series: pd.Series) -> pd.Series:
    """Convert various indicator representations to boolean values."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0) > 0

    lowered = series.astype(str).str.strip().str.lower()
    truthy = {"true", "yes", "y", "1", "是", "有", "选择"}
    return lowered.isin(truthy)


# ---------------------------------------------------------------------------
# Crosstab helpers
# ---------------------------------------------------------------------------


def compute_crosstab(
    df: pd.DataFrame,
    row: str,
    column: str,
    *,
    group: Optional[str] = None,
    normalize: Optional[str] = None,
    dropna: bool = True,
    margins: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return the crosstab table and its long-form representation for plotting."""

    if group:
        columns_arg: Iterable[pd.Series] = [df[column], df[group]]
    else:
        columns_arg = df[column]

    table = pd.crosstab(
        df[row],
        columns_arg,
        dropna=dropna,
        normalize=normalize,
        margins=margins,
    )

    # Ensure names exist so downstream labelling behaves as expected
    if not table.index.name:
        table.index.name = row
    if isinstance(table.columns, pd.MultiIndex):
        new_names = list(table.columns.names)
        for idx, name in enumerate(new_names):
            if not name:
                new_names[idx] = [column, group][idx] if group else column
        table.columns.set_names(new_names, inplace=True)
    elif not table.columns.name:
        table.columns.name = column

    plot_table = table.copy()
    if normalize:
        plot_table = plot_table * 100

    if isinstance(plot_table.columns, pd.MultiIndex):
        long_df = (
            plot_table.stack(list(range(len(plot_table.columns.names)))).reset_index(name="数值")
        )
        column_names = [name or f"维度{i+1}" for i, name in enumerate(plot_table.columns.names)]
        for idx, col_name in enumerate(column_names, start=1):
            level_key = f"level_{idx}"
            if level_key in long_df.columns:
                long_df.rename(columns={level_key: col_name}, inplace=True)
    else:
        long_df = plot_table.stack().reset_index(name="数值")
        long_df.rename(columns={"level_1": column}, inplace=True)

    long_df.rename(columns={row: "行变量"}, inplace=True)
    if normalize:
        long_df["数值"] = long_df["数值"].astype(float).round(2)

    return table, long_df


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame into UTF-8-SIG encoded CSV bytes for download."""

    return df.to_csv(index=False).encode("utf-8-sig")

