---
name: survey-data-analysis
description: |
  问卷调研数据分析专家技能。专为用户研究员/市场研究员服务，覆盖从原始数据到深度洞察的全链路。
  支持 CSV / XLSX / SPSS .sav 数据加载，自动识别 0-1 二元 / 1-5 数值量表 / 文本量表
  ("非常不满意-非常满意") 并归一化。
  
  能力清单：
  (1) 数据加载 + 类型识别 + 量表归一化（关键前置步骤）
  (2) 样本质量清洗：速答 / 直线作答 / 低质量开放题
  (3) 频率 / 交叉 / 多选题分析
  (4) 量表深度分析：李克特 / NPS / CSAT / CES / 相关性
  (5) 显著性检验：t / ANOVA / 卡方 自动派发
  (6) 驱动因素分析：回归 / IPA 矩阵 / Implicit Importance / Penalty-Reward
  (7) 用户分群：K-Means / 层次 / Persona 自动生成
  (8) ML 三件套：决策树（可读规则）/ 随机森林 / Permutation + XGBoost / LightGBM
  (9) 关联规则（Apriori / FP-Growth）
  (10) 因子分析 EFA / PCA / Cronbach's α
  (11) 市研专题：Van Westendorp PSM / Gabor-Granger / Conjoint+WTP / MaxDiff /
       Kano / TURF / 品牌漏斗 + 品牌力指数

  开放题文本 AI 处理（主题归纳/情感分析/方面级情感）请使用独立 skill: open-ended-text-analysis

  触发场景：分析问卷/调研数据、SPSS 数据分析、量表分析、用户分群、驱动因素、定价研究、
  功能优先级（MaxDiff/Kano）、品牌健康度、CBC/Conjoint
  关键词：问卷分析、调研数据、SPSS、sav、李克特、NPS、CSAT、聚类、persona、
  IPA、driver analysis、随机森林、XGBoost、关联规则、Apriori、Conjoint、MaxDiff、
  Kano、Van Westendorp、PSM、Gabor-Granger、TURF、品牌漏斗、brand equity
---

# 问卷调研数据分析

为用户研究员/市场研究员设计的端到端分析工作流。所有功能模块均独立放在 `scripts/`，按需 import。

## 核心原则

1. **类型识别前置** - 第一步永远是 `profile_dataframe()` + `auto_recode()`，把混乱数据归一化
2. **样本清洗第二** - 速答/直线/低质量必须先剔除
3. **N + % 双输出** - 每个分析结果同时含 N（样本量）和 %（比例），单看百分比会误判
4. **每个分析自带质检** - 返回 dict 含 `quality_check`，告诉研究员"这个结果可信吗、为什么、怎么改"
5. **统一输出** - 所有结果保存到 `survey_output_{timestamp}/`（含 .xlsx + charts/ + 报告.md）
6. **AI 文本独立** - 开放题处理调用 `open-ended-text-analysis` skill

## 输出格式约定（重要）

所有分析函数返回 **dict** 而不是裸 DataFrame，统一结构：

```python
result = some_analysis(df, ...)

result["table"]              # 主结果表（DataFrame）
result["summary"]            # 关键指标汇总
result["quality_check"]      # 质检报告（dict）
result["_qc"]                # QualityCheck 对象，可调用 .to_markdown()

# 看可读质检报告
print(result["_qc"].to_markdown())
```

每个表都会同时包含 **N（样本量）** 和 **%（比例）** 列。例如频率表：

| 取值 | 频次(N) | 有效总N | 缺失N | 百分比(%) | 累计百分比(%) |

**质检报告示例**：
```
### 质检报告：NPS 分析 - Q_推荐意愿
**整体评估**：⚠️ 警告 - 结果可参考但有局限（80/100）

**检查明细**：
- ⚠️ 样本量 (N=85)：样本量偏少（NPS 标准），结果可参考但置信区间会比较宽
    💡 如做分群/回归，建议补足到 300 人以上
- ✅ p值 (p=0.001)：极显著
- ℹ️ NPS 水平 (NPS=42.5)：良好
```

每次分析结束后，研究员可直接 `print(result["_qc"].to_markdown())` 读懂结果质量。

## 模块速查

### 数据 & 清洗
| 任务 | 模块 | 关键函数 |
|---|---|---|
| 加载 CSV/XLSX/SPSS | [io_utils.py](scripts/io_utils.py) | `load_data()`, `load_spss()` |
| **类型识别 + 量表归一化** ⭐ | [schema.py](scripts/schema.py) | `profile_dataframe()`, `auto_recode()`, `normalize_likert()`, `normalize_binary()` |
| 样本质量清洗 | [quality.py](scripts/quality.py) | `quality_cleanse()` |

### 基础统计
| 任务 | 模块 | 关键函数 |
|---|---|---|
| 频率/多选题 | [frequency.py](scripts/frequency.py) | `frequency_table()`, `aggregate_binary_multi()` |
| 交叉/筛选 | [crosstab.py](scripts/crosstab.py) | `compute_crosstab()`, `apply_filter()` |
| 量表（李克特/NPS/CSAT/CES/相关） | [scale.py](scripts/scale.py) | `likert_analysis()`, `nps_analysis()`, `csat_analysis()`, `correlation_analysis()` |
| **显著性检验**（自动派发） ⭐ | [significance.py](scripts/significance.py) | `compare_groups()`（auto t/ANOVA/卡方）, `posthoc_pairwise()` |

### 高级分析
| 任务 | 模块 | 关键函数 |
|---|---|---|
| **驱动因素 + IPA 矩阵** ⭐ | [driver.py](scripts/driver.py) | `driver_analysis()`, `importance_performance_matrix()`, `penalty_reward_analysis()` |
| 用户分群 | [cluster.py](scripts/cluster.py) | `cluster_users()`, `profile_clusters()` |
| Persona 生成 | [persona.py](scripts/persona.py) | `build_personas()`, `render_personas_markdown()` |
| **ML 三件套 + XGB/LGBM** ⭐ | [tree.py](scripts/tree.py) | `decision_tree_rules()`, `random_forest_importance()`, `permutation_importance_check()`, `xgboost_model()`, `lightgbm_model()`, `importance_triple_check()` |
| 关联规则 | [association.py](scripts/association.py) | `association_rules_apriori()`, `fp_growth_rules()` |
| 因子分析 / PCA / 信度 | [factor.py](scripts/factor.py) | `factor_analysis_efa()`, `pca_analysis()`, `cronbach_alpha()` |

### 市场研究专题
| 任务 | 模块 | 关键函数 |
|---|---|---|
| **定价研究** ⭐ | [pricing.py](scripts/pricing.py) | `van_westendorp_psm()`, `gabor_granger()` |
| **Conjoint + WTP** | [conjoint.py](scripts/conjoint.py) | `cbc_analysis()`, `market_simulator()`, `willingness_to_pay()` |
| **MaxDiff** | [maxdiff.py](scripts/maxdiff.py) | `maxdiff_count_analysis()`, `maxdiff_logit_utilities()` |
| **Kano 模型** | [kano.py](scripts/kano.py) | `kano_analysis()` |
| **TURF（覆盖最大化）** | [turf.py](scripts/turf.py) | `turf_analysis()`, `turf_curve()` |
| **品牌漏斗 + 品牌力** | [brand.py](scripts/brand.py) | `brand_funnel()`, `brand_equity_index()` |

### 输出
| 任务 | 模块 | 关键函数 |
|---|---|---|
| 可视化 | [viz.py](scripts/viz.py) | `create_bar_chart()`, `create_heatmap()`, `create_ipa_matrix()`, `create_funnel_chart()` |
| 输出管理 | [io_utils.py](scripts/io_utils.py) | `init_output()`, `save_excel()`, `save_chart()`, `save_report()` |

## 工作流（分阶段 + 用户确认）

本 skill 按 4 个阶段推进。**确认粒度由用户在 Gate 1 自己选定**，不要替用户决定。

### 🚦 三种确认模式（用户在 Gate 1 选）

在 Gate 1 输出"整体分析计划"时，必须同时给用户三个明确选项：

| 模式 | 含义 | 适合场景 |
|---|---|---|
| **A. 逐关确认（默认）** | Gate 1/2/3/4 都停下来等确认 | 第一次跑这份数据，想全程把关 |
| **B. 计划期确认** | 只在 Gate 1 确认整体计划，后面 Gate 2/3/4 自动按计划默认值跑完 | 信任计划、想一气呵成 |
| **C. 自动全跑** | 跳过所有 Gate，直接走完整流程 | 重复跑同类数据、demo、batch |

Gate 1 的输出末尾必须明确问：

> 请确认：
> [1] 按计划执行（**模式 A：逐关确认**，默认）
> [2] 按计划执行（**模式 B：只这次确认，后面自动跑**）
> [3] 按计划执行（**模式 C：跳过所有确认**）
> [4] 调整计划：…

如果用户没明示选哪个，默认按 A 处理（最保守）。

### 🛑 各模式下 Gate 2/3/4 的行为

**模式 A（逐关确认）**：到 Gate 2/3/4 时输出清单 + 显式问题，本轮回复以这个问题结束，等用户确认。

**模式 B（计划期确认）**：到 Gate 2/3/4 时**仍然输出当前清单/方案给用户看**（透明性很重要），但末尾不再问"请确认"，而是写「按 Gate 1 选定的默认值继续执行」，然后直接执行下一步。这样用户随时能在中途打断说"等一下，我要改 X"，但不主动卡停。

**模式 C（自动全跑）**：所有 Gate 跳过，直接连贯执行。在最终报告里注明「用户选择无确认全自动模式」。

### 模式切换

用户在任何时刻都可以说「停一下，切到模式 A」「后面都自动吧」之类的话。听到就立刻按新模式继续。

### 自检（每次到一个 Gate 时问自己）

- 用户在 Gate 1 选的是哪个模式？
- 当前模式下，这个 Gate 是要"停下问"还是"继续执行"？
- 如果是 A 或 B 中的 Gate 1，无论如何都必须停下问。

```
Phase 0: 加载 + 数据概览           → 自动执行
🛑 Gate 1: 输出「整体分析计划」     → 等用户确认/调整三步计划

Phase 1: 诊断清洗候选问题           → 自动执行（不实际改数据）
🛑 Gate 2: 输出「清洗清单」         → 用户勾选要做哪些清洗
Phase 1b: 执行用户确认的清洗

Phase 2: 提议「分析方案」           → 描述/显著性/驱动/IPA
🛑 Gate 3: 用户确认或增删
Phase 2b: 执行确认的分析

Phase 3: 提议「建模/深度方案」      → 聚类/树/因子/市研专题
🛑 Gate 4: 用户确认或增删
Phase 3b: 执行确认的分析 + 保存最终输出
```

### 阶段详细规范

#### Phase 0 + Gate 1：整体计划

加载数据 → 跑 `profile_dataframe()` → 不要直接 `auto_recode()`，先给用户看「我打算做什么」。

输出格式（必须包含三个部分）：

```markdown
## 数据概览
- 行 × 列、文件类型
- 类型识别结果汇总（量表 N 道、是否题 N 道、多选 N 道、开放题 N 道）
- 关键候选目标变量（NPS/CSAT/会员/留存等任何二元或连续题）

## 我准备做的三步分析

### 第 1 步：数据清洗
基于已识别的问题，候选清洗规则：
- [x] 默认建议项（用 [x] 表示）
- [ ] 不适用项标灰色或注「跳过：原因」

### 第 2 步：分析（描述统计 + 显著性 + 驱动）
- [x] 频率分布 - 列出哪些列
- [x] 量表分析 - 列出哪些列
- [x] 显著性检验 - 列出哪些分群维度
- [x] 驱动因素 - 目标变量是什么
- [ ] 跳过项注「无 X 题，跳过」

### 第 3 步：建模/深度（可选）
- [ ] 聚类（推荐特征 + K）
- [ ] 决策树规则
- [ ] 因子分析（如果共线性高）
- [ ] 市研专题（PSM/Conjoint/MaxDiff/Kano/TURF/品牌漏斗 - 仅当数据匹配）

**请确认（必须给出 4 个选项，参见上方「三种确认模式」）：**
- [1] 按计划执行（**逐关确认**，默认 - 模式 A）
- [2] 按计划执行（**只这次确认，后面自动跑** - 模式 B）
- [3] 按计划执行（**跳过所有确认** - 模式 C）
- [4] 调整计划：…
```

🛑 **Gate 1 是必停的**。无论用户最终选哪个模式，第一次都必须在这里停下让用户选。输出以上内容后立即结束本轮回复，不要在同一轮里开始执行 Phase 1。

记下用户选的模式，后续 Gate 2/3/4 按这个模式的规则处理。

#### Phase 1 + Gate 2：清洗清单

执行 `quality.py` 中的检测函数，但**不要直接 drop 样本**。先生成候选清单：

```markdown
## 检测到的样本质量问题

| 规则 | 影响样本数 | 占比 | 建议 |
|---|---|---|---|
| 直线作答（Q12-Q18 全选同档） | 17 | 13.9% | ✅ 建议剔除 |
| 速答（<10秒） | -- | -- | 无时长列，跳过 |
| 低质量开放题 | -- | -- | 无开放题列，跳过 |
| 缺失率>30% 的列 | 0 | -- | 无 |

## 检测到的字段问题
- Q4 「年收入」被识别为多选（含 ","），但应该是单选 → 是否手动修正？
- Q10 出现低频杂项「Jaws chip"、"Never"、"never"」 → 是否合并到「其他」？

## 默认清洗后的样本量
原始 122 → 清洗后 105（剔除率 13.9%）

**请确认：[1] 全部按建议执行 / [2] 跳过 X / [3] 其他调整**
```

按 Gate 1 选定的模式行为：
- **模式 A**：输出清单后停下等用户回应（本轮回复以"请确认"结束）。
- **模式 B**：输出清单 + 写明「按建议执行（默认值）」，然后直接执行 `quality_cleanse()`。用户中途插话可立即调整。
- **模式 C**：跳过清单输出，直接执行默认清洗。

**重要**：用户拒绝某项清洗时，不要劝阻，直接尊重。最终报告里记一行 ⚠️ 说明用户保留了哪些数据。

#### Phase 2 + Gate 3：分析方案

提议每个分析「做什么、用哪些列、为什么、产出」：

```markdown
## 准备执行的分析

### 描述统计
- 频率：性别、年龄、消费频率、会员卡、继续购买（5 列）
- 多选：购买品类（Q10）、推广渠道（Q19）
- 量表：Q12-Q18（7 道 1-5 评分）→ 输出 N、均值、Top2/Bottom2 Box、净推荐

### 显著性检验
对比 1：会员 vs 非会员，在 Q12-Q18 上的差异
对比 2：继续购买 vs 不继续，在 Q12-Q18 上的差异（流失诊断）
方法：自动派发 t/Mann-Whitney（数值）或卡方（类别）

### 驱动因素 + IPA
目标：Q20（继续购买，0/1）
特征：Q12, Q13, Q15, Q16, Q17（5 个属性评分）
方法：逻辑回归 + 重要性-表现矩阵

### 跳过的分析
- NPS：本数据无 0-10 推荐意愿题
- CSAT/CES：无对应量表
- 关联规则：可选，问我是否需要

**请确认：是否按以上分析执行？**
```

按 Gate 1 选定的模式行为：
- **模式 A**：输出方案后停下等用户回应。
- **模式 B**：输出方案 + 写明「按方案默认值执行」，然后直接跑分析。
- **模式 C**：跳过方案输出，直接跑。

#### Phase 3 + Gate 4：建模方案

```markdown
## 建模/深度分析方案

### [可选] 聚类分析
- 特征：Q12-Q18（7 维）
- K 值：自动用 silhouette 选（建议 2-5）
- 配套：群描述 + Persona 卡片

### [可选] 决策树（流失规则）
- 目标：Q20，特征：Q12-Q18
- max_depth=4 保证可读
- 产出：「如果 Q13<3 且 Q12<3 → 流失概率 X%」这种规则

### [可选] 因子分析
⚠️ Phase 2 检测到 Q12-Q18 共线性高（VIF>10），建议做 EFA 降维
- 输出：2-3 个潜在因子 + Cronbach α 信度

### 市研专题
本数据无 PSM/Conjoint/MaxDiff/Kano 题型，跳过

**请确认：执行哪些？或全部跳过直接出报告。**
```

按 Gate 1 选定的模式行为：
- **模式 A**：输出方案后停下等用户回应。
- **模式 B**：输出方案 + 写明「按方案默认值执行」，然后直接跑建模。
- **模式 C**：跳过方案输出，直接跑默认建模组合。

#### Phase 4：最终报告

按用户实际确认的步骤跑完，统一保存到 `survey_output_{timestamp}/`，
最终报告里**必须包含「用户决策记录」一节**，例如：

```markdown
## 用户决策记录
- ✅ Phase 1 清洗：按建议剔除 17 个直线作答（用户确认）
- ⚠️ 用户选择保留 5 个低频取值（"Never"/"Jaws chip" 等），未合并
- ✅ Phase 2 分析：全部按方案执行
- ⏩ Phase 3：用户跳过聚类和因子分析，仅做决策树
```

### 阶段间状态传递

各阶段之间用 pickle 中间文件传状态。约定文件路径：
```
/tmp/{skill}_state_{session_id}.pkl
```

每个阶段开始时读上一阶段的状态，结束时写入新状态。包含：
- `df_raw` / `df_clean`（当前可用的数据）
- `profile`（数据体检结果）
- `plan`（用户确认的整体计划）
- `cleaning_decisions`（用户对清洗的决定）
- `analysis_decisions` / `modeling_decisions`
- `results`（已执行的分析结果，用于最后汇总到 Excel）

### 用户在 Gate 1 之前就说 auto

如果用户在数据加载完、还没看到分析计划之前就明确说"auto / 一键全跑 / 你自己决定"之类的话，**直接进入模式 C**，跳过所有 Gate（包括 Gate 1）。但必须在最终报告里注明「用户选择无确认全自动模式」。

注意区分：用户**在 Gate 1 看完计划后**说"按计划跑"是模糊指令，按默认走模式 A（逐关确认）；如果想要 B/C，必须用户主动选。

完整代码示例见 [examples/full_workflow.py](examples/full_workflow.py)（一气全跑版本，不含交互）。
分阶段交互模板见 [examples/interactive_workflow.md](examples/interactive_workflow.md)。

## 数据类型自动识别（最关键的前置步骤）

研究员的问卷数据极其杂乱。同一份问卷里可能混着：
- 0/1 二元变量（是否购买、性别）
- 1-5 数值量表（满意度评分）
- 文本量表（"非常不满意 / 不满意 / 一般 / 满意 / 非常满意"）
- 0-10 NPS
- 多选题（用 ┋ 或 ; 分隔）

**永远先跑 profile + auto_recode**，后续所有分析才能正确：

```python
from scripts.io_utils import load_data
from scripts.schema import profile_dataframe, auto_recode

df = load_data("survey.sav")  # 自动识别 .csv/.xlsx/.sav
profile = profile_dataframe(df)
print(profile)  # 每列类型 + 建议
df_clean, log = auto_recode(df, profile)  # 文本量表→数值，是否→0/1
```

支持的内置量表词典：
- 满意度 5 级（非常不满意-非常满意）
- 同意度 5/7 级
- 频率（从不-总是）
- 重要性
- 中英文都支持

## 与其他 skill 的关系

- **开放题 AI 处理** → 使用 `open-ended-text-analysis` skill（独立维护，避免本 skill 加载 LLM 依赖）
- **行为日志 / 漏斗分析** → 使用 `funnel-analysis` 或 `event-analysis` skill
- **定性访谈分析** → 使用 `interview-analyst` 或 `mixed-methods-ux-research` skill

## 依赖

```
基础: pandas numpy scipy plotly openpyxl kaleido
统计: statsmodels factor-analyzer
SPSS:  pyreadstat
ML:    scikit-learn xgboost lightgbm mlxtend
聚类:  kmodes（可选，混合数值+类别聚类）
降维:  umap-learn（可选，t-SNE/UMAP 可视化）
```

按需安装。例如只做基础分析时不需要 xgboost/lightgbm。
