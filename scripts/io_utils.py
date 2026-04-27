"""
数据加载与输出管理。

包含：
  - load_data: 统一入口，自动识别 .csv / .xlsx / .sav / .tsv
  - load_csv: CSV 多编码尝试
  - load_spss: SPSS .sav 加载（保留 value labels）
  - init_output / save_excel / save_chart / save_report
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd


def load_data(file_path: str, **kwargs) -> pd.DataFrame:
    """
    统一加载入口，根据扩展名自动选择 reader。
    支持：.csv / .tsv / .xlsx / .xls / .sav (SPSS) / .parquet
    """
    ext = Path(file_path).suffix.lower()
    if ext == ".csv":
        return load_csv(file_path, **kwargs)
    if ext == ".tsv":
        return load_csv(file_path, sep="\t", **kwargs)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(file_path, **kwargs)
    if ext == ".sav":
        return load_spss(file_path, **kwargs)
    if ext == ".parquet":
        return pd.read_parquet(file_path, **kwargs)
    raise ValueError(f"不支持的文件类型: {ext}")


def load_csv(
    file_path: str,
    encodings: tuple[str, ...] = ("utf-8", "utf-8-sig", "gbk", "gb18030"),
    **kwargs,
) -> pd.DataFrame:
    """尝试多种编码读取 CSV。"""
    for enc in encodings:
        try:
            return pd.read_csv(file_path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法解析，尝试的编码: {encodings}")


def load_spss(file_path: str, apply_value_labels: bool = True) -> pd.DataFrame:
    """
    加载 SPSS .sav 文件。需要 pyreadstat。

    参数：
      apply_value_labels: True 时把数值代码替换为 SPSS 中的标签文本
                          （如 1 → "非常满意"），False 时保留数值

    返回：DataFrame（保留 metadata 在 df.attrs["spss_meta"]）
    """
    try:
        import pyreadstat
    except ImportError as e:
        raise ImportError("加载 .sav 需要 pyreadstat：pip install pyreadstat") from e

    df, meta = pyreadstat.read_sav(file_path, apply_value_formats=apply_value_labels)
    df.attrs["spss_meta"] = {
        "column_labels": meta.column_labels,
        "value_labels": meta.value_labels,
        "variable_value_labels": meta.variable_value_labels,
    }
    return df


def init_output(base_dir: str = ".", prefix: str = "survey_output") -> dict:
    """初始化输出目录，返回路径字典。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, f"{prefix}_{timestamp}")
    charts_dir = os.path.join(output_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)
    return {
        "root": output_dir,
        "charts": charts_dir,
        "excel": os.path.join(output_dir, "分析结果.xlsx"),
        "report": os.path.join(output_dir, "分析报告.md"),
    }


def save_excel(path: str, sheets_dict: dict[str, pd.DataFrame]) -> None:
    """保存多个 DataFrame 到 Excel 的不同 sheet。"""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets_dict.items():
            # Excel sheet 名最长 31 字符
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def save_chart(fig, name: str, charts_dir: str, scale: int = 2) -> str:
    """保存 Plotly 图表为 PNG。"""
    path = os.path.join(charts_dir, f"{name}.png")
    fig.write_image(path, scale=scale)
    return path


def save_report(path: str, title: str, sections: list[tuple[str, str]]) -> None:
    """生成 Markdown 分析报告。sections: [(标题, 内容), ...]"""
    lines = [f"# {title}", f"\n生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n"]
    for sec_title, content in sections:
        lines.append(f"## {sec_title}\n")
        lines.append(str(content) + "\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
