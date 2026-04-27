"""
ML 三件套 + 梯度提升：决策树 / 随机森林 / Permutation / XGBoost / LightGBM。
返回 dict 含质检报告。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .quality_report import (
    QualityCheck,
    check_class_balance,
    check_sample_size,
)


def _prepare_xy(df: pd.DataFrame, target: str, features: list[str]):
    sub = df[[target] + features].dropna()
    y = sub[target]
    X = pd.get_dummies(sub[features], drop_first=True)
    return X, y, sub


def _is_classification(y) -> bool:
    return y.nunique() <= 10 and y.dtype.kind in "biuO"


def _add_common_ml_qc(qc: QualityCheck, y, classification: bool, score: float, score_name: str = "score"):
    """所有 ML 模型共用的质检：样本量、类别平衡、模型表现。"""
    n_obs = len(y)
    qc.add(*check_sample_size(n_obs, min_n=100, recommended_n=500, context="ML 模型"))

    if classification:
        class_counts = y.value_counts().to_dict()
        qc.add(*check_class_balance(class_counts))

    # 评估指标解读
    if classification:
        if score < 0.6:
            qc.add(score_name, "fail", f"{round(score, 3)}", "准确率低于 60%，模型几乎没有预测力", "检查特征/换更复杂的模型")
        elif score < 0.75:
            qc.add(score_name, "warn", f"{round(score, 3)}", "准确率中等，但需注意是否在简单类别上偏向", "看 confusion matrix 而非整体 accuracy")
        else:
            qc.add(score_name, "pass", f"{round(score, 3)}", "准确率较好", "")
    else:
        if score < 0.1:
            qc.add(score_name, "fail", f"R²={round(score, 3)}", "R² 低于 0.1，几乎无解释力", "可能漏关键变量")
        elif score < 0.3:
            qc.add(score_name, "warn", f"R²={round(score, 3)}", "R² 中等，方向性参考", "")
        else:
            qc.add(score_name, "pass", f"R²={round(score, 3)}", "R² 较好", "")


def decision_tree_rules(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    max_depth: int = 4,
    min_samples_leaf: int = 30,
    classification: bool | None = None,
    random_state: int = 42,
) -> dict:
    """
    决策树（可读规则）。返回 dict：
      model, rules_text, feature_importances (含 N), score, quality_check
    """
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

    X, y, _ = _prepare_xy(df, target, features)
    if classification is None:
        classification = _is_classification(y)

    qc = QualityCheck(analysis_name=f"决策树 - {target}")

    cls = DecisionTreeClassifier if classification else DecisionTreeRegressor
    model = cls(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=random_state)
    model.fit(X, y)

    rules_text = export_text(model, feature_names=list(X.columns))
    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_.round(4),
    }).sort_values("importance", ascending=False)

    score = float(model.score(X, y))
    _add_common_ml_qc(qc, y, classification, score, "训练集表现")

    qc.add(
        "深度限制",
        "info",
        f"max_depth={max_depth}",
        f"已限制深度{max_depth}保证规则可读，准确率会比深树低",
        "如果只看准确率，用随机森林；要规则就保持浅树",
    )

    # 检查是否过拟合（叶子样本量过少警告已通过 min_samples_leaf 保证）
    n_leaves = model.get_n_leaves()
    if n_leaves > 30:
        qc.add(
            "树的复杂度",
            "warn",
            f"{n_leaves} 个叶子",
            "叶子节点过多，规则不易解读",
            "降低 max_depth 或调高 min_samples_leaf",
        )

    return {
        "model": model,
        "rules_text": rules_text,
        "feature_importances": importance,
        "summary": {
            "score": round(score, 4),
            "n_leaves": n_leaves,
            "classification": classification,
            "n_obs": len(y),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def random_forest_importance(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    n_estimators: int = 300,
    classification: bool | None = None,
    random_state: int = 42,
) -> dict:
    """随机森林特征重要性。"""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    X, y, _ = _prepare_xy(df, target, features)
    if classification is None:
        classification = _is_classification(y)

    cls = RandomForestClassifier if classification else RandomForestRegressor
    model = cls(n_estimators=n_estimators, random_state=random_state, oob_score=True, n_jobs=-1)
    model.fit(X, y)

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_.round(4),
    }).sort_values("importance", ascending=False)

    qc = QualityCheck(analysis_name=f"随机森林 - {target}")
    oob = float(model.oob_score_)
    _add_common_ml_qc(qc, y, classification, oob, "OOB 得分")

    qc.add(
        "OOB 得分",
        "info",
        f"{round(oob, 3)}",
        "OOB 是袋外样本表现，相当于免费的交叉验证（比训练集得分更可靠）",
        "",
    )

    return {
        "model": model,
        "feature_importances": importance,
        "summary": {
            "oob_score": round(oob, 4),
            "n_estimators": n_estimators,
            "classification": classification,
            "n_obs": len(y),
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def permutation_importance_check(
    model,
    X: pd.DataFrame,
    y,
    n_repeats: int = 10,
    random_state: int = 42,
) -> dict:
    """
    Permutation Importance（更可靠，对高基数变量无偏）。
    返回 dict 含 table + 质检。
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=-1
    )
    table = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean.round(4),
        "importance_std": result.importances_std.round(4),
    }).sort_values("importance_mean", ascending=False)

    qc = QualityCheck(analysis_name="Permutation Importance")
    qc.add(*check_sample_size(len(y)))

    # 标准差大说明重要性不稳
    table["不稳定"] = table["importance_std"] > table["importance_mean"].abs() * 0.5
    n_unstable = int(table["不稳定"].sum())
    if n_unstable > 0:
        qc.add(
            "重要性稳定性",
            "warn",
            f"{n_unstable} 个变量不稳定",
            "部分变量的重要性估计波动大（标准差>均值的 50%），排序不可靠",
            f"增加 n_repeats（当前 {n_repeats}）或扩充样本",
        )
    else:
        qc.add("重要性稳定性", "pass", f"全部稳定", "重要性估计可靠", "")

    qc.add(
        "为何用此方法",
        "info",
        "更可靠",
        "比 sklearn 的 feature_importances_ 更可靠（后者对高基数变量有偏）",
        "",
    )

    return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}


def xgboost_model(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    classification: bool | None = None,
    random_state: int = 42,
    **kwargs,
) -> dict:
    """XGBoost 模型 + 特征重要性。"""
    try:
        import xgboost as xgb
    except ImportError as e:
        raise ImportError("XGBoost 需要：pip install xgboost") from e

    X, y, _ = _prepare_xy(df, target, features)
    if classification is None:
        classification = _is_classification(y)

    cls = xgb.XGBClassifier if classification else xgb.XGBRegressor
    default_params = dict(n_estimators=200, max_depth=4, learning_rate=0.1,
                         random_state=random_state, n_jobs=-1)
    default_params.update(kwargs)
    model = cls(**default_params)
    model.fit(X, y)

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_.round(4),
    }).sort_values("importance", ascending=False)

    qc = QualityCheck(analysis_name=f"XGBoost - {target}")
    score = float(model.score(X, y))
    _add_common_ml_qc(qc, y, classification, score, "训练集表现")
    qc.add(
        "过拟合提醒",
        "warn",
        "训练集得分",
        "XGBoost 训练集得分通常虚高，请用交叉验证或留出测试集评估真实表现",
        "用 sklearn.model_selection.cross_val_score 评估",
    )

    return {
        "model": model,
        "feature_importances": importance,
        "summary": {"score": round(score, 4), "classification": classification, "n_obs": len(y)},
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def lightgbm_model(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    classification: bool | None = None,
    random_state: int = 42,
    **kwargs,
) -> dict:
    """LightGBM 模型 + 特征重要性。"""
    try:
        import lightgbm as lgb
    except ImportError as e:
        raise ImportError("LightGBM 需要：pip install lightgbm") from e

    X, y, _ = _prepare_xy(df, target, features)
    if classification is None:
        classification = _is_classification(y)

    cls = lgb.LGBMClassifier if classification else lgb.LGBMRegressor
    default_params = dict(n_estimators=200, max_depth=-1, learning_rate=0.1,
                         random_state=random_state, n_jobs=-1, verbose=-1)
    default_params.update(kwargs)
    model = cls(**default_params)
    model.fit(X, y)

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_.round(4),
    }).sort_values("importance", ascending=False)

    qc = QualityCheck(analysis_name=f"LightGBM - {target}")
    score = float(model.score(X, y))
    _add_common_ml_qc(qc, y, classification, score, "训练集表现")
    qc.add("速度优势", "info", "LightGBM", "比 XGBoost 快 2-10 倍，大数据首选", "")

    return {
        "model": model,
        "feature_importances": importance,
        "summary": {"score": round(score, 4), "classification": classification, "n_obs": len(y)},
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def importance_triple_check(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    classification: bool | None = None,
) -> dict:
    """
    三件套交叉验证：决策树 / 随机森林 / Permutation。返回综合排名。
    """
    tree_res = decision_tree_rules(df, target, features, classification=classification)
    rf_res = random_forest_importance(df, target, features, classification=classification)

    X, y, _ = _prepare_xy(df, target, features)
    perm_res = permutation_importance_check(rf_res["model"], X, y)

    merged = (
        tree_res["feature_importances"].rename(columns={"importance": "决策树"})
        .merge(
            rf_res["feature_importances"].rename(columns={"importance": "随机森林"}),
            on="feature", how="outer",
        )
        .merge(
            perm_res["table"].rename(columns={"importance_mean": "Permutation"})[["feature", "Permutation"]],
            on="feature", how="outer",
        )
        .fillna(0)
    )
    for col in ["决策树", "随机森林", "Permutation"]:
        merged[f"{col}_rank"] = merged[col].rank(ascending=False)
    merged["综合排名"] = merged[["决策树_rank", "随机森林_rank", "Permutation_rank"]].mean(axis=1)
    merged = merged.sort_values("综合排名").drop(
        columns=["决策树_rank", "随机森林_rank", "Permutation_rank"]
    ).reset_index(drop=True)

    qc = QualityCheck(analysis_name="特征重要性三件套交叉验证")
    qc.add(*check_sample_size(len(y), min_n=100))
    # 检查三种方法的一致性
    top3_tree = set(tree_res["feature_importances"].head(3)["feature"])
    top3_rf = set(rf_res["feature_importances"].head(3)["feature"])
    top3_perm = set(perm_res["table"].head(3)["feature"])
    common = top3_tree & top3_rf & top3_perm
    if len(common) >= 2:
        qc.add(
            "方法一致性",
            "pass",
            f"Top3 共有 {len(common)} 个",
            f"三种方法都把 {', '.join(common)} 排在前 3，结论可信",
            "",
        )
    elif len(common) == 1:
        qc.add(
            "方法一致性",
            "warn",
            f"Top3 共有 1 个",
            "三种方法只在 1 个变量上一致，重要性排序可能受方法影响",
            "重点关注「综合排名」前几位",
        )
    else:
        qc.add(
            "方法一致性",
            "warn",
            "Top3 无共同变量",
            "三种方法分歧大，可能特征间高度相关导致重要性分摊",
            "考虑做相关性分析或因子分析合并相似变量",
        )

    return {"table": merged, "quality_check": qc.to_dict(), "_qc": qc}
