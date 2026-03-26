---
name: survey-data-analysis
description: |
  问卷调研数据分析专家技能。支持CSV数据清洗、频率分析、交叉分析和AI文本分类。
  触发场景：(1) 用户需要分析问卷/调研数据 (2) 需要做频率统计、交叉表分析
  (3) 需要对开放题文本进行分类编码 (4) 需要清洗和筛选CSV数据
  关键词：问卷分析、调研数据、频率分析、交叉分析、文本分类、数据清洗、crosstab、survey
---

# 问卷调研数据分析

针对问卷调研数据的完整分析工作流，支持数据清洗、频率分析、交叉分析和AI文本分类。

## 核心能力

1. **数据清洗** - CSV加载、列管理、多条件筛选、数据概览
2. **频率分析** - 单选题/多选题频数统计与可视化
3. **交叉分析** - 交叉表、行列百分比、热力图
4. **文本分类** - 基于LLM的few-shot文本分类

## 输出管理

所有分析结果统一保存到 `survey_output/` 文件夹：

```
survey_output/
├── 分析报告.md          # 结论和报告
├── 分析结果.xlsx        # 所有数据表（多sheet）
└── charts/              # 所有图表
    ├── Q1_频率分布.png
    ├── Q2_多选题分布.png
    └── 交叉分析_性别_满意度.png
```

### 初始化输出目录

```python
import os
from datetime import datetime

def init_output(base_dir="."):
    """初始化输出目录，返回路径字典"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, f"survey_output_{timestamp}")
    charts_dir = os.path.join(output_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)
    return {
        "root": output_dir,
        "charts": charts_dir,
        "excel": os.path.join(output_dir, "分析结果.xlsx"),
        "report": os.path.join(output_dir, "分析报告.md")
    }

paths = init_output()
```

### 保存Excel（多sheet）

```python
def save_excel(path, sheets_dict):
    """保存多个DataFrame到Excel的不同sheet"""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets_dict.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)

# 示例
save_excel(paths["excel"], {
    "频率分析_Q1": freq_df,
    "频率分析_Q2多选": multi_freq,
    "交叉分析_性别_满意度": crosstab.reset_index(),
    "文本分类结果": classified_df
})
```

### 保存图表

```python
def save_chart(fig, name, charts_dir):
    """保存Plotly图表为PNG"""
    path = os.path.join(charts_dir, f"{name}.png")
    fig.write_image(path, scale=2)
    return path

# 示例
save_chart(fig, "Q1_频率分布", paths["charts"])
```

### 生成报告

```python
def save_report(path, title, sections):
    """
    生成Markdown分析报告
    sections: [(标题, 内容), ...]
    """
    lines = [f"# {title}", f"\n生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}\n"]
    for sec_title, content in sections:
        lines.append(f"## {sec_title}\n")
        lines.append(content + "\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# 示例（报告必须包含"主要发现"结论章节）
save_report(paths["report"], "问卷调研分析报告", [
    ("数据概览", f"- 有效样本：{len(df)}份\n- 字段数：{df.shape[1]}个"),
    ("Q1 满意度分析", "满意度整体较高，'非常满意'占比45.2%，详见图表。"),
    ("Q2 使用渠道", "微信为最主要渠道(78%)，其次为抖音(52%)。"),
    ("交叉分析发现", "女性用户满意度显著高于男性(p<0.05)。"),
    ("主要发现", (
        "1. 整体满意度高：4分及以上占92.1%，续报率达98.81%。\n"
        "2. 核心诉求集中：Q5多选中Choice6(71.9%)和Choice3(66.6%)选择率最高。\n"
        "3. 性别差异不显著：男女续报率相差仅0.16个百分点。"
    ))
])
```

## 数据加载

```python
import pandas as pd

def load_csv(file_path, encodings=("utf-8", "utf-8-sig", "gbk")):
    """尝试多种编码读取CSV"""
    for enc in encodings:
        try:
            return pd.read_csv(file_path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法解析，尝试的编码: {encodings}")

df = load_csv("data.csv")
```

## 二进制编码多选题分析

当多选题以 `Q5_Choice1, Q5_Choice2, ..., Q5_Choice12` 形式存储（每列值为0或1）时，
使用 `aggregate_binary_multi()` 而非 `explode_multi()`。

```python
def aggregate_binary_multi(df, col_prefix, col_range=None, col_names=None):
    """
    聚合二进制编码的多选题（每列=0/1）。

    参数：
      col_prefix: 列名前缀，如 "Q5_Choice"
      col_range: range或列表，如 range(1,13) 表示Choice1~Choice12
      col_names: 可选，每个选项的显示名称（与col_range等长）

    返回：按选择率降序排列的频率表 DataFrame
    """
    if col_range is None:
        # 自动检测该前缀的所有列
        cols = sorted([c for c in df.columns if c.startswith(col_prefix)])
    else:
        cols = [f"{col_prefix}{i}" for i in col_range]

    # 过滤掉不存在的列
    cols = [c for c in cols if c in df.columns]
    if not cols:
        raise KeyError(f"未找到以'{col_prefix}'开头的列，请检查列名")

    total = len(df)
    rows = []
    for i, col in enumerate(cols):
        count = int(df[col].sum())
        label = col_names[i] if col_names and i < len(col_names) else col
        rows.append({
            "选项": label,
            "频次": count,
            "选择率(%)": round(count / total * 100, 2)
        })

    result = pd.DataFrame(rows).sort_values("选择率(%)", ascending=False).reset_index(drop=True)
    return result

# 使用示例（Q5_Choice1 ~ Q5_Choice12 为0/1列）
q5_freq = aggregate_binary_multi(df, "Q5_Choice", range(1, 13))
```

## 频率分析

```python
def frequency_table(series, dropna=True, top_n=None):
    """生成频率表"""
    values = series.dropna() if dropna else series
    freq = values.value_counts()
    if top_n:
        freq = freq.head(top_n)
    total = len(values)
    return pd.DataFrame({
        "取值": freq.index.astype(str),
        "频次": freq.values,
        "百分比(%)": (freq / total * 100).round(2).values
    })

# 单选题
freq_df = frequency_table(df["Q1_单选题"])

# 多选题（自动检测分隔符）
def detect_delimiter(series, candidates=["┋", ";", "；", "|", "｜", ",", "，"]):
    """自动检测多选题分隔符"""
    sample = series.dropna().astype(str).head(100)
    for delim in candidates:
        if sample.str.contains(delim, regex=False).any():
            return delim
    return ";"

def explode_multi(series, sep=None):
    """拆分多选题，sep=None时自动检测分隔符"""
    if sep is None:
        sep = detect_delimiter(series)
    return series.dropna().astype(str).str.split(sep).explode().str.strip()

# 自动检测分隔符
multi_freq = frequency_table(explode_multi(df["Q2_多选题"]))
```

## 交叉分析

```python
def compute_crosstab(df, row, column, normalize=None, margins=False):
    """
    交叉表分析
    normalize: None(频数), "index"(行%), "columns"(列%), "all"(总%)
    """
    table = pd.crosstab(df[row], df[column], normalize=normalize, margins=margins)
    if normalize:
        table = table * 100
    return table

crosstab = compute_crosstab(df, "性别", "满意度", normalize="index")
```

## 条件筛选

```python
def apply_filter(df, column, operator, value):
    """
    筛选操作符:
    - 数值: between, gt, ge, lt, le, eq, neq
    - 文本: contains, not_contains, eq, neq
    - 通用: isin, notin, isna, notna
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
```

## 文本分类

```python
from anthropic import Anthropic

def classify_texts(texts, instruction, examples, model="claude-sonnet-4-20250514"):
    """
    批量文本分类
    examples: [(文本, 分类), ...]
    """
    client = Anthropic()
    results = []
    for text in texts:
        prompt = [instruction, "分类示例："]
        for src, label in examples:
            prompt.append(f"- 《{src}》 -> {label}")
        prompt.append(f"\n待分类：《{text}》\n仅返回分类名称：")
        resp = client.messages.create(
            model=model, max_tokens=64,
            messages=[{"role": "user", "content": "\n".join(prompt)}]
        )
        results.append({"文本": text, "分类": resp.content[0].text.strip()})
    return pd.DataFrame(results)
```

## 可视化

```python
import plotly.express as px

def create_bar_chart(df, x, y, title):
    fig = px.bar(df, x=x, y=y, text=y, title=title)
    fig.update_traces(texttemplate="%{text:.1f}%")
    return fig

def create_pie_chart(df, values, names, title):
    fig = px.pie(df, values=values, names=names, title=title, hole=0.2)
    return fig

def create_heatmap(crosstab, title):
    fig = px.imshow(crosstab, text_auto=".1f", color_continuous_scale="Blues", title=title)
    return fig
```

## 完整工作流示例

```python
# 1. 初始化
paths = init_output()
df = load_csv("survey_data.csv")

# 2. 频率分析
freq_q1 = frequency_table(df["Q1_满意度"])
fig1 = create_bar_chart(freq_q1, "取值", "百分比(%)", "Q1 满意度分布")
save_chart(fig1, "Q1_满意度分布", paths["charts"])

# 3. 多选题分析
multi_q2 = frequency_table(explode_multi(df["Q2_渠道"]))
fig2 = create_bar_chart(multi_q2, "取值", "百分比(%)", "Q2 使用渠道")
save_chart(fig2, "Q2_使用渠道", paths["charts"])

# 4. 交叉分析
ct = compute_crosstab(df, "性别", "Q1_满意度", normalize="index")
fig3 = create_heatmap(ct, "性别 × 满意度")
save_chart(fig3, "交叉_性别_满意度", paths["charts"])

# 5. 文本分类
classified = classify_texts(df["开放题"].dropna().tolist(), "判断反馈类型", [
    ("页面加载太慢", "性能问题"),
    ("按钮找不到", "易用性问题"),
    ("很好用", "正向反馈")
])

# 6. 保存Excel
save_excel(paths["excel"], {
    "Q1频率": freq_q1,
    "Q2多选频率": multi_q2,
    "交叉分析": ct.reset_index(),
    "文本分类": classified
})

# 7. 生成报告
save_report(paths["report"], "问卷分析报告", [
    ("数据概览", f"有效样本{len(df)}份"),
    ("主要发现", "1. 满意度整体较高\n2. 微信为主要渠道\n3. 女性满意度更高")
])

print(f"✅ 分析完成，结果保存在: {paths['root']}")
```

## 依赖

```
pandas numpy plotly openpyxl kaleido anthropic
```
