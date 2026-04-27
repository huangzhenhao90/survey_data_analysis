# 问卷调研数据分析（Survey Data Analysis）

面向用户研究员和市场研究员的端到端问卷分析工具包。从原始数据加载到深度洞察输出，覆盖全链路分析需求。

## 核心特性

- **数据类型自识别**：自动区分 0-1 二元、1-5 数值量表、文本量表（"非常不满意-非常满意"），一键归一化
- **样本质量清洗**：自动检测速答、直线作答、低质量开放题等常见问题
- **N+% 双输出**：每个分析结果同时包含样本量和比例，避免百分比误判
- **质检报告内置**：每个分析自带质量评估（可信度评分 + 改进建议）
- **分阶段工作流**：4 个 Gate 确认点，支持全自动/逐关确认/仅计划确认三种模式
- **模块化设计**：每个功能独立脚本，按需导入，不强制安装所有依赖

## 分析能力

### 基础统计
- 频率分析 / 交叉分析 / 多选题聚合
- 李克特量表 / NPS / CSAT / CES 分析
- 显著性检验（自动派发 t 检验 / ANOVA / 卡方）

### 高级分析
- 驱动因素分析 + IPA 重要性-表现矩阵
- Penalty-Reward 分析
- 用户分群（K-Means / 层次聚类）
- Persona 自动生成
- 决策树可读规则 / 随机森林 / Permutation Importance
- XGBoost / LightGBM 模型
- 关联规则（Apriori / FP-Growth）
- 因子分析 EFA / PCA / Cronbach's α 信度

### 市场研究专题
| 方法 | 用途 |
|---|---|
| Van Westendorp PSM | 价格敏感度测试 |
| Gabor-Granger | 价格弹性分析 |
| Conjoint (CBC) + WTP | 联合分析 + 支付意愿 |
| MaxDiff | 最大差异度量（功能优先级） |
| Kano 模型 | 需求分类（基本/期望/兴奋型） |
| TURF | 组合覆盖最大化 |
| 品牌漏斗 + 品牌力指数 | 品牌健康度诊断 |

## 快速开始

```python
from scripts.io_utils import load_data, init_output, save_report
from scripts.schema import profile_dataframe, auto_recode

# 1. 加载数据（自动识别 .csv / .xlsx / .sav）
df = load_data("survey.sav")

# 2. 数据体检 + 类型自动识别
profile = profile_dataframe(df)
print(profile)

# 3. 量表归一化（文本量表 → 数值，是否 → 0/1）
df_clean, log = auto_recode(df, profile)
```

### 完整工作流示例

```python
from scripts.io_utils import load_data, init_output, save_report
from scripts.schema import profile_dataframe, auto_recode
from scripts.quality import quality_cleanse
from scripts.scale import nps_analysis, likert_analysis, correlation_analysis
from scripts.significance import compare_groups
from scripts.driver import driver_analysis, importance_performance_matrix

# 加载 + 体检 + 归一化
df = load_data("survey.csv")
profile = profile_dataframe(df)
df, _ = auto_recode(df, profile)

# 清洗
df, cleanse_report = quality_cleanse(df, profile)

# NPS 分析
nps_result = nps_analysis(df, "推荐意愿")
print(nps_result["_qc"].to_markdown())  # 质检报告

# 显著性检验
sig = compare_groups(df, grouping_col="会员", target_cols=["Q12", "Q13", "Q14"])

# 驱动因素 + IPA
driver = driver_analysis(df, target="继续购买", features=["Q12", "Q13", "Q15"])
ipa = importance_performance_matrix(driver)

# 保存
output = init_output()
save_report(output["report_path"], "## 分析报告\n...")
```

参考 `examples/full_workflow.py` 查看一气呵成的完整流程。

## 数据支持

- **格式**：CSV / TSV / Excel (.xlsx/.xls) / SPSS (.sav) / Parquet
- **量表类型**：0-1 二元 / 0-10 NPS / 1-5, 1-7 李克特 / 文本量表（中英文）
- **多选题**：分隔符格式或二元编码格式均支持

## 依赖

```
基础: pandas numpy scipy plotly openpyxl kaleido
统计: statsmodels factor-analyzer
SPSS:  pyreadstat
ML:    scikit-learn xgboost lightgbm mlxtend
聚类:  kmodes（可选，混合数值+类别聚类）
降维:  umap-learn（可选，可视化）
```

按需安装。仅做基础分析不需要 xgboost / lightgbm。

## 与其他 Skill 的关系

- **开放题 AI 文本处理** → `open-ended-text-analysis` skill
- **行为日志 / 漏斗分析** → `funnel-analysis` 或 `event-analysis` skill
- **定性访谈分析** → `interview-analyst` skill

## 适用场景

问卷分析、SPSS 数据分析、量表评估、用户分群、驱动因素诊断、定价研究、功能优先级排序（MaxDiff/Kano）、品牌健康度监测、联合分析（CBC/Conjoint）

## 输出格式

所有分析函数返回统一 dict 结构：

```python
result["table"]          # 主结果表（DataFrame）
result["summary"]        # 关键指标汇总
result["quality_check"]  # 质检报告（dict）
result["_qc"]            # QualityCheck 对象，可调用 .to_markdown()
```

每个表同时包含 N（样本量）和 %（比例）列。

## 许可

MIT License
