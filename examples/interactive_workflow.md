# 分阶段交互式工作流模板

本文档给 Claude 提供「如何执行 4 个 Gate」的具体模板。SKILL.md 是规范，本文档是示范。

## 状态文件约定

每个 Phase 结束时把状态写到 `/tmp/sda_state.pkl`（sda = survey-data-analysis）。
下个 Phase 开始时读它。状态字段：

```python
state = {
    "df_raw": pd.DataFrame,        # 原始加载的数据
    "df_clean": pd.DataFrame,      # 清洗后（Phase 1b 后才有）
    "profile": pd.DataFrame,       # profile_dataframe 结果
    "recode_log": dict,            # auto_recode 日志
    "plan": dict,                  # Gate 1 用户确认的计划
    "cleaning_decisions": dict,    # Gate 2 用户对清洗的决定
    "analysis_decisions": dict,    # Gate 3 决定
    "modeling_decisions": dict,    # Gate 4 决定
    "results": dict,               # {sheet_name: DataFrame} 已执行的分析
    "decision_log": list,          # 所有用户决定的时间戳记录
}
```

## Phase 0 代码模板

```python
import sys, pickle
sys.path.insert(0, '/path/to/skill/scripts')
from scripts.io_utils import load_data
from scripts.schema import profile_dataframe

df_raw = load_data(file_path)
profile = profile_dataframe(df_raw)

# 类型分布汇总
type_counts = profile['类型'].value_counts().to_dict()

# 候选目标变量识别
binary_cols = profile[profile['类型'].isin(['binary_yesno', 'binary_01'])]['列名'].tolist()
likert_cols = profile[profile['类型'].isin(['likert_numeric', 'likert_text', 'numeric_continuous'])]['列名'].tolist()
multi_cols = profile[profile['类型'] == 'nominal_multi']['列名'].tolist()
open_cols = profile[profile['类型'] == 'open_text']['列名'].tolist()

state = {
    "df_raw": df_raw,
    "profile": profile,
    "type_counts": type_counts,
    "candidates": {
        "binary": binary_cols,
        "likert": likert_cols,
        "multi": multi_cols,
        "open_text": open_cols,
    },
}
with open('/tmp/sda_state.pkl', 'wb') as f:
    pickle.dump(state, f)
```

然后立刻输出 Gate 1 给用户。

## Gate 1 输出模板

```markdown
## 数据概览
- **数据**：{N} 行 × {M} 列（来自 `{file_path}`）
- **类型识别**：
  - 量表题 N 道：{列名简写}
  - 是否题 N 道：{列名简写}
  - 单选题 N 道
  - 多选题 N 道：{列名}
  - 开放题 N 道：{列名}
  - 时间戳/ID：{列名}

- **候选目标变量**：
  - {Q9 会员卡} - 二元，可作分群
  - {Q20 继续购买} - 二元，适合做留存/流失分析
  - 没有 NPS（0-10）题

- **关键提醒**：
  - {Q4 年收入} 因含「,」被误识别为多选，建议清洗时手动修正

---

## 我准备做的三步分析

### 第 1 步：数据清洗
- [x] 直线作答检测（Q12-Q18 全选同档 → 预计剔除 ~10-20 个）
- [ ] 速答检测 — 跳过（无作答时长列）
- [ ] 低质量开放题检测 — 跳过（无开放题）
- [x] 类型归一化（auto_recode 把是/否 → 0/1）
- [?] Q4 字段修复：是否手动转单选？请告诉我

### 第 2 步：分析
- [x] 频率分布：性别 / 年龄 / 消费频率 / 会员卡 / 继续购买
- [x] 多选题：Q10 购买品类 / Q19 推广渠道
- [x] 量表分析：Q12-Q18（1-5 分）→ 均值/Top2Box/Bottom2Box/净推荐
- [x] 显著性对比：
  - 会员 vs 非会员（Q9）
  - 继续 vs 流失（Q20）← 流失诊断
- [x] 驱动因素：目标=Q20，特征=Q12-Q17
- [x] IPA 矩阵：用 Q20 做隐含重要性
- [ ] NPS — 跳过（无 0-10 推荐题）
- [ ] CSAT/CES — 跳过

### 第 3 步：建模/深度（可选）
- [ ] 聚类：基于 Q12-Q18 找 2-4 类用户
- [ ] 决策树：流失诊断规则
- [ ] 因子分析：如果 Phase 2 发现共线性高就建议做
- [ ] 市研专题：本数据无 PSM/Conjoint/MaxDiff/Kano 题型

---

**请确认**：
- 直接按计划执行？
- 还是要调整？比如：「跳过聚类」「目标变量改成 Q9」「加一个 Q5 消费频率的交叉分析」
```

等用户回复。

## Gate 2 输出模板

执行 quality 模块的诊断函数（不实际剔除）：

```python
from scripts.quality import detect_speeders, detect_straightlining, detect_low_effort_text

# 直线作答候选
matrix_cols = [...Q12-Q18...]
sl = detect_straightlining(df, matrix_cols, threshold=1.0)
n_sl = len(sl)

# 缺失率高的列
missing = profile[profile['缺失率(%)'] > 30]

# 低频取值（仅多选/单选）
# ...
```

输出：

```markdown
## 检测到的样本质量问题

| 规则 | 影响样本数 | 占比 | 默认建议 |
|---|---|---|---|
| 直线作答（Q12-Q18 全部相同） | 17 | 13.9% | ✅ 剔除 |
| 速答 | -- | -- | 跳过：无作答时长 |
| 低质量开放题 | -- | -- | 跳过：无开放题 |
| 列缺失率>30% | 0 | -- | 无 |

## 检测到的字段问题

- **Q4 年收入**被识别为多选（包含「,」如「RM25,000」），建议改为单选
- **Q10 购买品类** 出现低频杂项：「Jaws chip」(1)、「Never」(1)、「never」(1) — 拼写错误？是否合并？
- **Q5 消费频率** 出现低频取值：「Daily」(1)、「Never」(4) — 是否合并到「其他」？

## 类型转换（auto_recode 的副作用）
- Q9 会员卡：Yes/No → 1/0
- Q20 继续购买：Yes/No → 1/0

## 默认清洗后的样本量
原始 **122** → 清洗后 **105**（剔除率 13.9%）

---

**请确认**：
- [1] 全部按建议执行
- [2] 我要调整：（请说明，例如「保留直线作答」「Q5 的 Daily/Never 不合并」「Q10 拼写错误手动改成 Never」）
```

用户确认后再实际清洗。

```python
# 用户确认后
from scripts.schema import auto_recode
from scripts.quality import quality_cleanse

state = pickle.load(open('/tmp/sda_state.pkl', 'rb'))
df, log = auto_recode(state['df_raw'], state['profile'])

# 按用户决定的清洗规则
cleanse_kwargs = {}
if state['cleaning_decisions']['straightline']:
    cleanse_kwargs['matrix_cols'] = state['cleaning_decisions']['matrix_cols']

df_clean, q_log = quality_cleanse(df, **cleanse_kwargs)

state['df_clean'] = df_clean
state['recode_log'] = log
state['quality_log'] = q_log
pickle.dump(state, open('/tmp/sda_state.pkl', 'wb'))
```

## Gate 3 输出模板

```markdown
## 准备执行的分析（基于清洗后 N=105）

### 1. 描述统计
| 任务 | 列 | 函数 |
|---|---|---|
| 单选频率 × 5 | Q1, Q2, Q5, Q9, Q20 | `frequency_table()` |
| 多选题 × 2 | Q10 购买品类, Q19 推广渠道 | `multi_select_frequency()` |
| 李克特量表 | Q12-Q18 (7 题) | `likert_analysis()` |

### 2. 显著性检验（自动派发 t / Mann-Whitney / 卡方）
| 对比 | 分群变量 | 因变量 |
|---|---|---|
| 会员价值 | Q9 会员卡 (0/1) | Q12-Q18 (7 题) |
| 流失诊断 | Q20 继续购买 (0/1) | Q12-Q18 (7 题) |

### 3. 驱动因素 + IPA
- 逻辑回归：目标 Q20，特征 Q12, Q13, Q15, Q16, Q17（剔除 Q14 促销重要性、Q18 商务场景偏好——后两者不算"属性评分"）
- IPA 矩阵：重要性=与 Q20 的相关；表现=均值

### 4. 相关性分析
- Q12-Q18 之间的 Pearson 相关
- 标记 |r|≥0.3 且 p<0.05 的对，提示共线性

---

**请确认**：
- 按上面执行？
- 调整？（例如：「驱动分析也加上 Q14、Q18」「换成线性回归」「先跳过相关性」）
```

执行后保存所有结果到 `state['results']`：

```python
results = {}
results['性别'] = freq_res['table']
results['量表评分'] = likert_res['table']
results['会员vs非会员显著性'] = ...
# ...
state['results'] = results
```

## Gate 4 输出模板

```markdown
## 建模/深度分析方案

### [可选] 聚类分析
- 推荐特征：Q12-Q18（7 维）+ Q9 会员卡
- K 值：自动选（silhouette 最高）
- 输出：每群人数、画像、Persona 卡片

### [可选] 决策树（流失诊断规则）
- 目标：Q20，特征：Q12-Q18 + Q5 消费频率
- max_depth=4
- 输出："如果 Q13<3 → 流失概率 75%" 这种可读规则

### [推荐] 因子分析（EFA）
⚠️ Phase 2 检测到 Q12-Q18 共线性高（VIF>10），EFA 可降维
- 输出：2-3 个因子 + 载荷 + Cronbach α
- 后续可用因子分代替原始 Q 跑回归

### 市研专题
- PSM 定价：✗ 无 4 个价格题
- Conjoint：✗ 无选择任务
- MaxDiff：✗ 无 best/worst 题
- Kano：✗ 无功能/非功能成对题
- TURF：可选 — 把 Q10 购买品类做覆盖最大化分析
- 品牌漏斗：✗ 无知晓→考虑→购买的全漏斗题

---

**请确认**：
- 全部 4 项都执行？
- 只做某几项？（例如「只做决策树和因子分析」）
- 全部跳过，直接出最终报告？
```

执行后跑 Phase 4：保存输出。

## Phase 4：最终报告

汇总所有结果到 Excel 和 Markdown 报告。**报告必须包含「用户决策记录」章节**：

```python
from scripts.io_utils import init_output, save_excel, save_report

paths = init_output(base_dir=base_dir, prefix='survey_output')
save_excel(paths['excel'], state['results'])

# 决策记录
decision_log = state.get('decision_log', [])
decision_section = (
    "本次分析的所有决策点：\n\n"
    + "\n".join(f"- {entry}" for entry in decision_log)
)

sections = [
    ("数据概览", "..."),
    ("用户决策记录", decision_section),  # ← 必须有
    ("核心发现", "..."),
    # ...
]
save_report(paths['report'], "调研分析报告", sections)
```

decision_log 示例条目：
- `Phase 1 清洗：用户确认按默认建议执行（剔除 17 个直线作答）`
- `Phase 1 ⚠️ 用户选择保留 Q5 的 "Daily" 和 "Never" 低频取值，未合并`
- `Phase 2 分析：用户在默认基础上额外加了 Q4 收入与 Q11 客单价的交叉`
- `Phase 3 ⏩ 用户跳过聚类和因子分析，仅做决策树`

## 例外：用户要求一键全跑

如果用户开头就说「不用确认」「one-shot」「auto」「直接跑」，跳过所有 Gate：

```python
# 直接按默认走完，最后报告里注明
state['mode'] = 'one_shot'
# ... 走 examples/full_workflow.py 的逻辑
```

最终报告里写一句：
> ⚠️ 本次为「无确认全自动模式」，所有清洗/分析步骤按默认配置执行，未经用户逐步确认。

## 关键提醒

1. **不要批量提问**。每个 Gate 一次只问一组决策，等用户回复再进下一步
2. **默认要合理**。即使用户什么都不回复，按默认配置也能跑出有价值的分析
3. **尊重用户决定**。用户拒绝某项清洗 → 不要劝阻 → 但在最终报告留痕
4. **状态写盘**。每个 Phase 结束都更新 `/tmp/sda_state.pkl`，避免上下文丢失
5. **决策日志**。所有用户的关键回复都追加到 `state['decision_log']`，用于最终报告
