"""
质检报告基础设施。

每个分析函数返回的 dict 都应带 `quality_check` 字段，结构由 QualityCheck 类构建。
研究员可以通过 `to_markdown()` 拿到大白话的可读报告。

设计原则：
  1. 每个 check 都有 status（pass/warn/fail）+ value + 大白话 msg
  2. 整体 level 取最严重的：fail > warn > pass
  3. recommendations 给出可执行建议（不只是报警）
  4. score 0-100 是经验值，给一个直观感受

通用规则函数返回 5 元组 (name, status, value, msg, recommendation)，
配合 QualityCheck.add(*check_xxx(...)) 直接展开。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


STATUS_ICONS = {
    "pass": "✅",
    "warn": "⚠️",
    "fail": "❌",
    "info": "ℹ️",
}

LEVEL_LABELS = {
    "通过": "✅ 通过 - 结果可信",
    "警告": "⚠️ 警告 - 结果可参考但有局限",
    "不可用": "❌ 不可用 - 强烈建议修复后再分析",
}


@dataclass
class CheckItem:
    """单条质检结果。"""
    name: str                    # 检查项名（如 "样本量"）
    status: str                  # pass / warn / fail / info
    value: str                   # 实际值（如 "N=480"）
    msg: str                     # 大白话解释
    recommendation: str = ""     # 可选：改进建议


@dataclass
class QualityCheck:
    """质检报告构建器。"""
    analysis_name: str = "分析"
    checks: list[CheckItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    extra_info: dict = field(default_factory=dict)

    def add(self, name: str, status: str, value: str, msg: str, recommendation: str = "") -> "QualityCheck":
        """添加一条质检结果。status: pass / warn / fail / info"""
        self.checks.append(CheckItem(name, status, value, msg, recommendation))
        if recommendation:
            self.recommendations.append(recommendation)
        return self

    def warn(self, msg: str) -> "QualityCheck":
        self.warnings.append(msg)
        return self

    def recommend(self, msg: str) -> "QualityCheck":
        self.recommendations.append(msg)
        return self

    @property
    def level(self) -> str:
        """整体质量等级。"""
        statuses = [c.status for c in self.checks]
        if "fail" in statuses:
            return "不可用"
        if "warn" in statuses:
            return "警告"
        return "通过"

    @property
    def score(self) -> int:
        """0-100 经验分。每个 fail 扣 30，每个 warn 扣 10。"""
        if not self.checks:
            return 100
        score = 100
        for c in self.checks:
            if c.status == "fail":
                score -= 30
            elif c.status == "warn":
                score -= 10
        return max(0, score)

    def to_dict(self) -> dict:
        return {
            "analysis_name": self.analysis_name,
            "level": self.level,
            "score": self.score,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "value": c.value,
                    "msg": c.msg,
                    "recommendation": c.recommendation,
                }
                for c in self.checks
            ],
            "warnings": self.warnings,
            "recommendations": self.recommendations,
            "extra_info": self.extra_info,
        }

    def to_markdown(self) -> str:
        """生成研究员可读的 Markdown 报告。"""
        lines = []
        lines.append(f"### 质检报告：{self.analysis_name}")
        lines.append(f"**整体评估**：{LEVEL_LABELS.get(self.level, self.level)}（{self.score}/100）\n")

        if self.checks:
            lines.append("**检查明细**：")
            for c in self.checks:
                icon = STATUS_ICONS.get(c.status, "•")
                lines.append(f"- {icon} **{c.name}** ({c.value})：{c.msg}")
                if c.recommendation:
                    lines.append(f"    💡 {c.recommendation}")
            lines.append("")

        if self.warnings:
            lines.append("**额外提醒**：")
            for w in self.warnings:
                lines.append(f"- ⚠️ {w}")
            lines.append("")

        if self.recommendations:
            unique_recs = list(dict.fromkeys(self.recommendations))  # 去重保序
            lines.append("**改进建议**：")
            for r in unique_recs:
                lines.append(f"- 💡 {r}")
            lines.append("")

        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<QualityCheck level={self.level} score={self.score} n_checks={len(self.checks)}>"


# ---------- 通用质检规则 ----------
# 所有规则都返回 5 元组 (name, status, value_str, msg, recommendation)
# 配合 qc.add(*check_xxx(...)) 直接展开使用。


def check_sample_size(
    n: int,
    min_n: int = 30,
    recommended_n: int = 100,
    context: str = "",
) -> tuple[str, str, str, str, str]:
    """
    样本量检查。

    规则：
      n < min_n: fail
      min_n <= n < recommended_n: warn
      n >= recommended_n: pass

    研究员视角：
      <30 几乎做不出可靠统计，>100 才适合做分群/回归
    """
    name = "样本量"
    ctx = f"（{context}）" if context else ""
    if n < min_n:
        return (
            name,
            "fail",
            f"N={n}",
            f"样本量太少{ctx}，统计结果不稳定，换一批数据可能完全不同",
            f"建议至少 {min_n} 人，做分群/回归则需 {recommended_n}+ 人",
        )
    if n < recommended_n:
        return (
            name,
            "warn",
            f"N={n}",
            f"样本量偏少{ctx}，结果可参考但置信区间会比较宽",
            f"如做分群/回归，建议补足到 {recommended_n} 人以上",
        )
    return (name, "pass", f"N={n}", f"样本量充足{ctx}", "")


def check_missing_rate(
    missing_pct: float,
    threshold_warn: float = 10,
    threshold_fail: float = 30,
) -> tuple[str, str, str, str, str]:
    """
    缺失率检查。
      <10%: pass / 10-30%: warn / >30%: fail
    """
    name = "缺失率"
    val = f"{round(missing_pct, 1)}%"
    if missing_pct >= threshold_fail:
        return (
            name,
            "fail",
            val,
            "缺失率过高，剩余样本可能有系统性偏差（不回答的人和回答的人特征可能不同）",
            "检查是否问题设计有问题，或考虑剔除该题",
        )
    if missing_pct >= threshold_warn:
        return (
            name,
            "warn",
            val,
            "缺失率偏高，注意结果可能不代表全体",
            "可以做一下「填答 vs 未填答」的群组对比",
        )
    return (name, "pass", val, "缺失率低，结果可信", "")


def check_percentage_sum(
    pct_sum: float,
    expected: float = 100,
    tolerance: float = 1.0,
    context: str = "百分比之和",
) -> tuple[str, str, str, str, str]:
    """
    百分比之和校验。多选题/分类题常见错误：分子分母不一致导致和≠100%。
    """
    name = "百分比之和"
    diff = abs(pct_sum - expected)
    val = f"{round(pct_sum, 2)}%"
    if diff < tolerance:
        return (name, "pass", val, f"{context}≈{expected}%，结果一致", "")
    if diff < tolerance * 5:
        return (
            name,
            "warn",
            val,
            f"{context}={pct_sum:.2f}% 偏离 {expected}% ({diff:.2f} 个点)，可能有四舍五入误差",
            "无大碍，但若是单选题应严格=100%，请检查",
        )
    return (
        name,
        "fail",
        val,
        f"{context}={pct_sum:.2f}% 严重偏离 {expected}%",
        "可能是分母不一致（如单选题用了多选汇总），请检查计算逻辑",
    )


def check_low_freq_categories(
    freq_table_n: dict,
    threshold: int = 5,
) -> tuple[str, str, str, str, str]:
    """低频取值检查。<5 个样本的取值统计意义弱。"""
    name = "低频取值"
    low = {k: v for k, v in freq_table_n.items() if v < threshold}
    if not low:
        return (name, "pass", "0 个低频项", f"所有取值频次≥{threshold}", "")
    return (
        name,
        "warn",
        f"{len(low)} 个低频项",
        f"以下取值样本太少（<{threshold}）：{', '.join(map(str, list(low.keys())[:5]))}{'...' if len(low) > 5 else ''}",
        "建议合并到「其他」或扩充样本",
    )


def check_class_balance(class_counts: dict) -> tuple[str, str, str, str, str]:
    """类别平衡检查（用于二分类目标变量）。"""
    name = "类别平衡"
    total = sum(class_counts.values())
    if total == 0:
        return (name, "fail", "N=0", "无样本", "")
    min_pct = min(class_counts.values()) / total * 100
    val = f"最小类 {round(min_pct, 1)}%"
    if min_pct < 1:
        return (
            name,
            "fail",
            val,
            "类别极度不平衡，模型几乎学不到少数类",
            "用过采样/下采样，或改换分析框架",
        )
    if min_pct < 5:
        return (
            name,
            "warn",
            val,
            "类别偏不平衡，少数类预测会不准",
            "评估时关注少数类的 recall 而非整体 accuracy",
        )
    return (name, "pass", val, "类别分布平衡", "")


def check_vif(vif_dict: dict, threshold_warn: float = 5, threshold_fail: float = 10) -> tuple[str, str, str, str, str]:
    """VIF 共线性检查。VIF>10 严重共线，回归系数不稳。"""
    name = "VIF 共线性"
    high = {k: v for k, v in vif_dict.items() if v >= threshold_warn}
    if not high:
        return (name, "pass", "全部 VIF<5", "变量之间相对独立", "")
    max_vif = max(high.values())
    max_var = max(high, key=high.get)
    val = f"max VIF={round(max_vif, 1)} ({max_var})"
    if max_vif >= threshold_fail:
        return (
            name,
            "fail",
            val,
            f"「{max_var}」与其他变量严重共线，单独看其系数会误导",
            f"剔除该变量，或与高相关的变量合并/做因子分析",
        )
    return (
        name,
        "warn",
        val,
        f"「{max_var}」与其他变量有共线性，系数解读时谨慎",
        "回归排序可信，但不要盯着单个系数大小做决策",
    )


def check_r_squared(r2: float) -> tuple[str, str, str, str, str]:
    """R² 解释力检查。"""
    name = "R² 解释力"
    val = f"R²={round(r2, 3)}"
    if r2 < 0.1:
        return (
            name,
            "fail",
            val,
            f"模型只能解释 {r2*100:.0f}% 的变异，几乎没有预测力",
            "可能漏了关键变量；或目标变量本身随机性强",
        )
    if r2 < 0.3:
        return (
            name,
            "warn",
            val,
            f"模型解释了 {r2*100:.0f}% 的变异，预测力一般",
            "可作为方向性参考，不可用于精确预测",
        )
    if r2 < 0.6:
        return (name, "pass", val, f"模型解释了 {r2*100:.0f}% 的变异，解释力中等偏上", "")
    return (name, "pass", val, f"模型解释了 {r2*100:.0f}% 的变异，解释力强", "")


def check_chi2_expected(expected: list[list], threshold: int = 5) -> tuple[str, str, str, str, str]:
    """卡方检验的期望频数检查。"""
    name = "卡方期望频数"
    flat = [v for row in expected for v in row]
    n_low = sum(1 for v in flat if v < threshold)
    pct = n_low / len(flat) * 100 if flat else 0
    val = f"{n_low}/{len(flat)} 格 ({round(pct, 1)}%)"
    if pct > 20:
        return (
            name,
            "fail",
            val,
            f"超过 20% 的格子期望频数<{threshold}，卡方检验失效",
            "合并稀疏类别，或用 Fisher 精确检验",
        )
    if pct > 0:
        return (
            name,
            "warn",
            val,
            f"少数格子期望频数<{threshold}，结果有轻度偏差",
            "如果担心，可改用 Fisher 精确检验",
        )
    return (name, "pass", val, "所有格子期望频数充足", "")


def check_silhouette(score: float) -> tuple[str, str, str, str, str]:
    """聚类轮廓系数检查。"""
    name = "聚类质量"
    val = f"silhouette={round(score, 3)}"
    if score < 0.25:
        return (
            name,
            "fail",
            val,
            "聚类质量差：各群之间区分不清，可能没有真正的群体结构",
            "试试不同的 K，或换特征/换聚类方法",
        )
    if score < 0.5:
        return (
            name,
            "warn",
            val,
            "聚类质量一般：群间有重叠，可参考但不要绝对化",
            "结合业务解读，看群是否有实际差异",
        )
    return (name, "pass", val, "聚类质量好：群间区分清晰", "")


def check_cluster_sizes(sizes: dict, total: int) -> tuple[str, str, str, str, str]:
    """群规模检查。最小群<5%: warn；<1%: fail。"""
    name = "群规模"
    min_size = min(sizes.values())
    min_pct = min_size / total * 100
    min_label = min(sizes, key=sizes.get)
    val = f"最小群 N={min_size} ({round(min_pct, 1)}%)"
    if min_pct < 1:
        return (
            name,
            "fail",
            val,
            f"群「{min_label}」太小（<1%），无法可靠分析",
            "减少 K，或合并小群",
        )
    if min_pct < 5:
        return (
            name,
            "warn",
            val,
            f"群「{min_label}」偏小（<5%），描述统计意义有限",
            "考虑合并小群，或单独定性研究",
        )
    return (name, "pass", val, "各群规模均匀", "")


def check_effect_size(value: float, type_: str = "cohens_d") -> tuple[str, str, str, str, str]:
    """效应量解释。让研究员知道「显著」≠「重要」。"""
    name = "效应量"
    abs_val = abs(value)
    val = f"{type_}={round(value, 3)}"

    thresholds = {
        "cohens_d":     (0.2, 0.5, 0.8),
        "eta_squared":  (0.01, 0.06, 0.14),
        "cramers_v":    (0.1, 0.3, 0.5),
        "correlation":  (0.1, 0.3, 0.5),
    }
    if type_ not in thresholds:
        return (name, "info", val, f"效应量 {round(value, 3)}", "")

    s, m, l = thresholds[type_]
    if abs_val < s:
        return (
            name,
            "warn",
            val,
            "效应量极小：即使统计显著，实际意义微乎其微",
            "样本量大时容易出现「假性显著」，建议结合业务判断",
        )
    if abs_val < m:
        return (name, "info", val, "效应量小：差异存在但不大", "")
    if abs_val < l:
        return (name, "pass", val, "效应量中等：差异有实际意义", "")
    return (name, "pass", val, "效应量大：差异显著且有实际意义", "")


def check_p_value(p: float, alpha: float = 0.05) -> tuple[str, str, str, str, str]:
    """显著性检查。提醒研究员显著≠重要。"""
    name = "显著性 p 值"
    val = f"p={round(p, 4)}"
    if p < 0.001:
        return (name, "pass", val, "极显著，差异不太可能是偶然", "但效应量小则实际意义有限")
    if p < alpha:
        return (name, "pass", val, f"显著（p<{alpha}）", "")
    if p < 0.1:
        return (name, "warn", val, "边际显著（0.05<p<0.1），证据不强", "扩充样本再看")
    return (name, "info", val, "不显著，未发现差异", "可能真无差异，也可能样本不够大")
