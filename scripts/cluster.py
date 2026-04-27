"""
用户分群（聚类）。返回 dict 含质检报告。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .quality_report import (
    QualityCheck,
    check_cluster_sizes,
    check_sample_size,
    check_silhouette,
)


def cluster_users(
    df: pd.DataFrame,
    features: list[str],
    n_clusters: int | None = None,
    method: str = "kmeans",
    standardize: bool = True,
    random_state: int = 42,
) -> dict:
    """
    用户聚类。返回 dict：
      labels: pd.Series（cluster 标签）
      summary: {n_clusters, silhouette, method, cluster_sizes_n, cluster_sizes_pct}
      quality_check: 质检
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score

    sub = df[features].apply(pd.to_numeric, errors="coerce").dropna()
    X = sub.values
    n_obs = len(sub)

    qc = QualityCheck(analysis_name=f"用户聚类 ({method})")
    qc.add(*check_sample_size(n_obs, min_n=50, recommended_n=200, context="聚类要求"))

    if standardize:
        X = StandardScaler().fit_transform(X)

    # 自动推荐 K
    if n_clusters is None:
        best_k, best_score = 2, -1
        from sklearn.cluster import KMeans
        for k in range(2, min(9, max(3, n_obs // 5))):
            model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labels_k = model.fit_predict(X)
            try:
                score = silhouette_score(X, labels_k)
                if score > best_score:
                    best_score, best_k = score, k
            except Exception:
                continue
        n_clusters = best_k
        qc.add(
            "K 值选择",
            "info",
            f"K={n_clusters}",
            f"在 K=2~8 范围内自动选择，silhouette 最高的 K={n_clusters}",
            "如果业务有特定 K 要求（如做 4 类 persona），可手动指定",
        )

    if method == "kmeans":
        from sklearn.cluster import KMeans
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = model.fit_predict(X)
    elif method == "hierarchical":
        from sklearn.cluster import AgglomerativeClustering
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        labels = model.fit_predict(X)
    elif method == "kprototypes":
        try:
            from kmodes.kprototypes import KPrototypes
        except ImportError as e:
            raise ImportError("K-Prototypes 需要 kmodes：pip install kmodes") from e
        cat_idx = [i for i, c in enumerate(features) if not pd.api.types.is_numeric_dtype(df[c])]
        model = KPrototypes(n_clusters=n_clusters, random_state=random_state)
        labels = model.fit_predict(df[features].values, categorical=cat_idx)
    else:
        raise ValueError(f"未知 method: {method}")

    try:
        score = float(silhouette_score(X, labels))
    except Exception:
        score = None

    cluster_series = pd.Series(labels, index=sub.index, name="cluster")

    # 群规模（N + %）
    sizes_n = cluster_series.value_counts().to_dict()
    sizes_pct = {
        k: round(v / n_obs * 100, 2) for k, v in sizes_n.items()
    }

    # 质检
    if score is not None:
        qc.add(*check_silhouette(score))
    qc.add(*check_cluster_sizes(sizes_n, n_obs))

    return {
        "labels": cluster_series,
        "summary": {
            "n_clusters": n_clusters,
            "n_obs": n_obs,
            "silhouette_score": round(score, 3) if score is not None else None,
            "method": method,
            "cluster_sizes_N": sizes_n,
            "cluster_sizes_pct": sizes_pct,
        },
        "quality_check": qc.to_dict(),
        "_qc": qc,
    }


def profile_clusters(
    df: pd.DataFrame,
    cluster_col: str,
    by_cols: list[str],
) -> dict:
    """
    刻画每个群的特征。返回 dict：
      table: 长表 [群, 群N, 群占比%, 变量, 群内值, 总体值, 差异]
      quality_check
    """
    rows = []
    overall = df[by_cols]
    n_total = len(df)
    cluster_sizes = df[cluster_col].value_counts().to_dict()

    for col in by_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            overall_mean = overall[col].mean()
            overall_std = overall[col].std()
            for cluster, sub in df.groupby(cluster_col):
                cluster_mean = sub[col].mean()
                z = (cluster_mean - overall_mean) / overall_std if overall_std > 0 else 0
                rows.append({
                    "群": cluster,
                    "群N": cluster_sizes[cluster],
                    "群占比(%)": round(cluster_sizes[cluster] / n_total * 100, 2),
                    "变量": col,
                    "类型": "数值",
                    "群内均值": round(float(cluster_mean), 2),
                    "总体均值": round(float(overall_mean), 2),
                    "差异(z-score)": round(float(z), 2),
                })
        else:
            for cluster, sub in df.groupby(cluster_col):
                top = sub[col].value_counts(normalize=True)
                if len(top) == 0:
                    continue
                top_val = top.index[0]
                top_pct = float(top.iloc[0])
                top_n = int((sub[col] == top_val).sum())
                overall_pct = float((overall[col] == top_val).mean())
                rows.append({
                    "群": cluster,
                    "群N": cluster_sizes[cluster],
                    "群占比(%)": round(cluster_sizes[cluster] / n_total * 100, 2),
                    "变量": col,
                    "类型": "类别",
                    "群内主导值": top_val,
                    "群内频次": top_n,
                    "群内占比(%)": round(top_pct * 100, 2),
                    "总体占比(%)": round(overall_pct * 100, 2),
                    "差异(pp)": round((top_pct - overall_pct) * 100, 2),
                })
    table = pd.DataFrame(rows)

    qc = QualityCheck(analysis_name="群体画像")
    if not table.empty and "差异(z-score)" in table.columns:
        max_z = table["差异(z-score)"].abs().max()
        if max_z < 0.5:
            qc.add(
                "群间差异",
                "warn",
                f"max |z|={round(max_z, 2)}",
                "各群在数值变量上差异较小，群间区分不明显",
                "考虑减少 K 或换更有区分度的特征",
            )
        else:
            qc.add(
                "群间差异",
                "pass",
                f"max |z|={round(max_z, 2)}",
                "存在显著区分群体的变量，群间画像清晰",
                "",
            )

    return {"table": table, "quality_check": qc.to_dict(), "_qc": qc}


def cluster_visualization_2d(
    df: pd.DataFrame,
    features: list[str],
    cluster_col: str,
    method: str = "pca",
):
    """降维到 2D 可视化散点图。"""
    from sklearn.preprocessing import StandardScaler
    import plotly.express as px

    sub = df[features + [cluster_col]].dropna()
    X = StandardScaler().fit_transform(sub[features])

    if method == "pca":
        from sklearn.decomposition import PCA
        coords = PCA(n_components=2).fit_transform(X)
    elif method == "tsne":
        from sklearn.manifold import TSNE
        coords = TSNE(n_components=2, random_state=42).fit_transform(X)
    elif method == "umap":
        try:
            import umap
            coords = umap.UMAP(n_components=2, random_state=42).fit_transform(X)
        except ImportError as e:
            raise ImportError("UMAP 需要：pip install umap-learn") from e
    else:
        raise ValueError(f"未知 method: {method}")

    plot_df = pd.DataFrame({
        "Dim1": coords[:, 0],
        "Dim2": coords[:, 1],
        "群": sub[cluster_col].astype(str).values,
    })
    return px.scatter(plot_df, x="Dim1", y="Dim2", color="群", title=f"聚类可视化（{method.upper()}）")
