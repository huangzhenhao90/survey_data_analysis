"""
完整工作流示例：从原始数据到分析报告。

涵盖：加载（含 .sav）→ 类型识别 → 归一化 → 清洗 →
描述统计 → 显著性检验 → 驱动分析 → 聚类 + Persona →
报告生成。

按需取用其中相关步骤即可，不必全部跑完。
"""

from scripts.io_utils import init_output, load_data, save_excel, save_chart, save_report
from scripts.schema import profile_dataframe, auto_recode
from scripts.quality import quality_cleanse
from scripts.frequency import frequency_table, aggregate_binary_multi
from scripts.crosstab import compute_crosstab
from scripts.scale import likert_analysis, nps_analysis, correlation_analysis, significant_pairs
from scripts.significance import compare_groups
from scripts.driver import driver_analysis, importance_performance_matrix
from scripts.cluster import cluster_users, profile_clusters
from scripts.persona import build_personas, render_personas_markdown
from scripts.tree import importance_triple_check
from scripts.viz import create_heatmap, create_ipa_matrix


def main():
    # 1. 初始化 + 加载（自动识别 .csv/.xlsx/.sav）
    paths = init_output()
    df_raw = load_data("survey.sav")

    # 2. 类型识别 + 归一化（关键前置）
    profile = profile_dataframe(df_raw)
    print("数据体检：")
    print(profile)
    df, recode_log = auto_recode(df_raw, profile)
    print(f"✅ 已转换 {len(recode_log['likert_text_converted'])} 个文本量表，"
          f"{len(recode_log['binary_yesno_converted'])} 个是否题")

    # 3. 样本质量清洗
    df, q_log = quality_cleanse(
        df,
        duration_col="作答时长",
        matrix_cols=["Q1_1", "Q1_2", "Q1_3", "Q1_4"],
        open_col="Q10_开放题",
        min_seconds=30,
    )
    print(f"剔除率: {q_log['剔除率(%)']}%，有效样本: {q_log['最终有效样本']}")

    # 4. 描述统计
    freq_age = frequency_table(df["Q5_年龄段"])
    multi_q2 = aggregate_binary_multi(df, "Q2_Choice", range(1, 13))

    # 5. 量表深度分析
    likert_df = likert_analysis(df, ["Q1_内容", "Q2_讲师", "Q3_服务"])
    nps = nps_analysis(df["Q_推荐意愿"])
    corr, pvals = correlation_analysis(
        df, ["Q1_内容", "Q2_讲师", "使用时长", "总满意度"]
    )
    sig = significant_pairs(corr, pvals)

    # 6. 显著性检验：会员 vs 非会员的满意度差异
    ttest = compare_groups(df, value_col="总满意度", group_col="是否会员")
    print(ttest["interpretation"])

    # 7. 驱动因素 + IPA 矩阵
    driver = driver_analysis(
        df,
        target="总满意度",
        predictors=["Q1_内容", "Q2_讲师", "Q3_服务", "Q4_价格"],
    )
    print("驱动因素排名:", driver["ranking"])
    ipa_df = importance_performance_matrix(
        df,
        satisfaction_col="总满意度",
        attribute_cols=["Q1_内容", "Q2_讲师", "Q3_服务", "Q4_价格"],
    )

    # 8. 聚类 + Persona
    cluster_labels, cluster_info = cluster_users(
        df,
        features=["使用频率", "客单价", "总满意度", "Q1_内容"],
        n_clusters=None,  # 自动推荐
    )
    df["cluster"] = cluster_labels
    cluster_profile = profile_clusters(
        df,
        cluster_col="cluster",
        by_cols=["年龄", "城市等级", "使用频率", "客单价", "总满意度"],
    )
    personas = build_personas(
        df,
        cluster_col="cluster",
        demo_cols=["年龄", "城市等级", "性别"],
        behavior_cols=["使用频率", "客单价"],
        attitude_cols=["总满意度", "Q1_内容"],
    )
    persona_md = render_personas_markdown(personas)

    # 9. ML 三件套：预测「未来 3 月会不会流失」
    if "未来流失" in df.columns:
        ml_imp = importance_triple_check(
            df,
            target="未来流失",
            features=["使用频率", "客单价", "总满意度", "Q4_价格"],
        )
        print("ML 三件套综合特征重要性：")
        print(ml_imp.head(10))

    # 10. 可视化
    ct = compute_crosstab(df, "性别", "Q1_内容", normalize="index")
    fig_ct = create_heatmap(ct, "性别 × 内容满意度")
    save_chart(fig_ct, "交叉_性别_内容", paths["charts"])

    fig_ipa = create_ipa_matrix(
        ipa_df, importance_col="重要性", performance_col="表现", label_col="属性"
    )
    save_chart(fig_ipa, "IPA_矩阵", paths["charts"])

    # 11. 保存 Excel（多 sheet）
    import pandas as pd
    save_excel(paths["excel"], {
        "数据体检": profile,
        "李克特分析": likert_df,
        "NPS": pd.DataFrame([nps]),
        "Q5频率": freq_age,
        "Q2多选频率": multi_q2,
        "驱动系数": driver["coefficients"],
        "IPA矩阵": ipa_df,
        "群描述": cluster_profile,
        "性别×内容": ct.reset_index(),
        "显著相关": sig,
    })

    # 12. 报告
    save_report(paths["report"], "问卷分析报告", [
        ("数据概览",
         f"有效样本 {q_log['最终有效样本']} 份（剔除率 {q_log['剔除率(%)']}%）"),
        ("量表评分",
         f"NPS = {nps['NPS']}（推荐者 {nps['推荐者(9-10)%']}%，"
         f"贬损者 {nps['贬损者(0-6)%']}%）"),
        ("驱动因素",
         f"对「总满意度」影响最大的 3 个变量：{', '.join(driver['ranking'][:3])}"),
        ("IPA 矩阵",
         f"待改进区: {ipa_df[ipa_df['象限']=='待改进区']['属性'].tolist()}"),
        ("用户分群",
         f"K={cluster_info['n_clusters']}，silhouette={cluster_info['silhouette_score']}\n\n"
         + persona_md),
        ("显著相关",
         f"共发现 {len(sig)} 组 |r|≥0.3 且 p<0.05 的相关对"),
    ])

    print(f"\n✅ 分析完成，结果保存在: {paths['root']}")


if __name__ == "__main__":
    main()
