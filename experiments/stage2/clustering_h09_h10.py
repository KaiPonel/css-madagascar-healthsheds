#!/usr/bin/env python3
"""
Stage 2: Clustering + H9 + H10

1. Clustering: K-Means, Hierarchical (Ward), DBSCAN
   Features: annual_mean_temp, temp_variability, distance_to_coast, area_km2,
             dst_hosp, dist_road, population_density, pop_growth_rate, nightlights
   Evaluation: Elbow, Silhouette, Calinski-Harabasz

2. H9: Do environmental-infrastructural clusters significantly predict health
   outcomes beyond individual predictors?
   Test: Compare R² of OLS with and without cluster dummies; F-test for joint significance.

3. H10: Does the wealth–health relationship vary across clusters?
   Test: Cluster-stratified regressions; compare IWI coefficients.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.cluster.hierarchy import dendrogram, linkage

from shared.config import (
    HEALTHSHED_DATASET, FIGURES_DIR, PLOT_STYLE,
    CLUSTERING_FEATURES, EXPORT_DIR, OUTPUT_DATA_DIR,
)
from shared.stats_utils import (
    run_ols, ols_summary_dict, format_regression_latex, save_figure,
)
import statsmodels.api as sm

plt.rcParams.update(PLOT_STYLE)


def run_clustering(df):
    """Run clustering algorithms and return cluster assignments."""
    print("=" * 70)
    print("STAGE 2: CLUSTERING")
    print("=" * 70)

    # Prepare features
    features = [f for f in CLUSTERING_FEATURES if f in df.columns]
    print(f"  Clustering features: {features}")
    df_feat = df[["fs_uid"] + features].dropna().copy()
    print(f"  Healthsheds with complete features: {len(df_feat)}")

    X = df_feat[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── K-Means: elbow + silhouette ──
    print("\n--- K-Means ---")
    k_range = range(2, 16)
    inertias = []
    silhouettes = []
    ch_scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
        ch_scores.append(calinski_harabasz_score(X_scaled, labels))
        print(f"    k={k:2d}: inertia={km.inertia_:.0f}, silhouette={silhouettes[-1]:.3f}, "
              f"CH={ch_scores[-1]:.0f}")

    best_k_sil = list(k_range)[np.argmax(silhouettes)]
    print(f"\n  Best k by silhouette: {best_k_sil}")

    # Elbow + Silhouette plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(list(k_range), inertias, "bo-", linewidth=1.5)
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (within-cluster sum of squares)")
    ax1.set_title("Elbow Method")
    ax1.axvline(x=best_k_sil, color="r", linestyle="--", alpha=0.7, label=f"Best k={best_k_sil}")
    ax1.legend()

    ax2.plot(list(k_range), silhouettes, "go-", linewidth=1.5)
    ax2.set_xlabel("Number of clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Score")
    ax2.axvline(x=best_k_sil, color="r", linestyle="--", alpha=0.7)
    plt.tight_layout()
    save_figure(fig, "clustering_elbow_silhouette.pdf")

    # Run K-Means with best k
    km_best = KMeans(n_clusters=best_k_sil, random_state=42, n_init=10)
    df_feat["cluster_kmeans"] = km_best.fit_predict(X_scaled)
    print(f"\n  K-Means ({best_k_sil} clusters) distribution:")
    print(df_feat["cluster_kmeans"].value_counts().sort_index().to_string())

    # ── Hierarchical Clustering (Ward) ──
    print("\n--- Hierarchical Clustering (Ward) ---")
    hc = AgglomerativeClustering(n_clusters=best_k_sil, linkage="ward")
    df_feat["cluster_hierarchical"] = hc.fit_predict(X_scaled)

    # ── DBSCAN ──
    print("\n--- DBSCAN ---")
    best_db_score = -1
    best_db_params = None
    for eps in [0.5, 0.8, 1.0, 1.5, 2.0]:
        for min_s in [5, 10, 15, 20]:
            db = DBSCAN(eps=eps, min_samples=min_s)
            labels_db = db.fit_predict(X_scaled)
            n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
            n_noise = (labels_db == -1).sum()
            if n_clusters >= 2 and n_noise < len(labels_db) * 0.5:
                score = silhouette_score(X_scaled[labels_db != -1],
                                        labels_db[labels_db != -1])
                if score > best_db_score:
                    best_db_score = score
                    best_db_params = (eps, min_s)

    if best_db_params:
        db = DBSCAN(eps=best_db_params[0], min_samples=best_db_params[1])
        df_feat["cluster_dbscan"] = db.fit_predict(X_scaled)
        n_db = len(set(df_feat["cluster_dbscan"])) - (1 if -1 in df_feat["cluster_dbscan"].values else 0)
        print(f"  Best DBSCAN: eps={best_db_params[0]}, min_samples={best_db_params[1]}, "
              f"{n_db} clusters, silhouette={best_db_score:.3f}")
    else:
        print("  DBSCAN: No suitable configuration found, skipping")
        df_feat["cluster_dbscan"] = -1

    # Use K-Means as primary clustering for subsequent analyses
    df_feat["cluster"] = df_feat["cluster_kmeans"]

    # ── Cluster Profiles ──
    print("\n--- Cluster Profiles ---")
    profiles = df_feat.groupby("cluster")[features].mean()
    print(profiles.round(2).to_string())

    # Heatmap of cluster profiles (z-scored)
    profiles_z = (profiles - profiles.mean()) / profiles.std()
    fig, ax = plt.subplots(figsize=(10, max(4, len(profiles) * 0.8 + 1)))
    sns.heatmap(profiles_z, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title(f"Cluster Profiles (z-scored, K-Means k={best_k_sil})")
    ax.set_ylabel("Cluster")
    plt.tight_layout()
    save_figure(fig, "clustering_profiles_heatmap.pdf")

    # Save cluster assignments
    cluster_path = OUTPUT_DATA_DIR / "cluster_assignments.csv"
    df_feat[["fs_uid", "cluster_kmeans", "cluster_hierarchical", "cluster_dbscan", "cluster"]].to_csv(
        cluster_path, index=False)
    print(f"\n  Saved cluster assignments: {cluster_path}")

    # ── Cluster Map ──
    print("\n--- Cluster Map ---")
    _plot_cluster_map(df_feat[["fs_uid", "cluster"]], best_k_sil)

    return df_feat[["fs_uid", "cluster"]], best_k_sil


def _plot_cluster_map(cluster_df, k):
    """Plot healthsheds on a map of Madagascar, colored by cluster assignment."""
    import geopandas as gpd
    from matplotlib.patches import Patch
    from shared.config import HEALTHSHEDS_SHP

    hs = gpd.read_file(HEALTHSHEDS_SHP)
    hs = hs.merge(cluster_df, on="fs_uid", how="left")

    # Cluster labels mapping the new cluster indices after outlier removal
    cluster_labels = {
        0: "C0: Warm coastal",
        1: "C1: Central highlands",
        2: "C2: Remote rural",
        3: "C3: Urban centres",
    }
    if k != 4:
        cluster_labels = {i: f"Cluster {i}" for i in range(k)}

    # Distinct, colorblind-friendly palette
    colors = ["#56B4E9", "#E69F00", "#CC79A7", "#009E73",
              "#F0E442", "#0072B2", "#D55E00", "#999999"][:k]

    fig, ax = plt.subplots(1, 1, figsize=(8, 12))

    # Plot unmatched healthsheds in light grey
    unmatched = hs[hs["cluster"].isna()]
    if len(unmatched) > 0:
        unmatched.plot(ax=ax, color="#E0E0E0", edgecolor="#CCCCCC", linewidth=0.1)

    # Plot each cluster
    for cluster_id in sorted(hs["cluster"].dropna().unique()):
        cluster_id = int(cluster_id)
        sub = hs[hs["cluster"] == cluster_id]
        sub.plot(ax=ax, color=colors[cluster_id % len(colors)],
                 edgecolor="white", linewidth=0.15)
                 
    # Add Zoom-in Inset for Antananarivo (Urban Centres)
    # Target bounds around Tana: lon [47.3, 47.7], lat [-19.1, -18.7]
    # Place inset in the top-left corner to avoid obscuring Madagascar
    axins = ax.inset_axes([0.02, 0.68, 0.4, 0.3])
    
    if len(unmatched) > 0:
        unmatched.plot(ax=axins, color="#E0E0E0", edgecolor="#CCCCCC", linewidth=0.1)
    for cluster_id in sorted(hs["cluster"].dropna().unique()):
        cluster_id = int(cluster_id)
        sub = hs[hs["cluster"] == cluster_id]
        sub.plot(ax=axins, color=colors[cluster_id % len(colors)],
                 edgecolor="white", linewidth=0.2)
                 
    axins.set_xlim(47.3, 47.7)
    axins.set_ylim(-19.1, -18.7)
    axins.set_xticklabels([])
    axins.set_yticklabels([])
    axins.set_title("Antananarivo (Zoom)")
    ax.indicate_inset_zoom(axins, edgecolor="black", alpha=0.8)

    # Manual legend using Patch handles
    legend_handles = []
    for cluster_id in sorted(hs["cluster"].dropna().unique()):
        cluster_id = int(cluster_id)
        label = cluster_labels.get(cluster_id, f"Cluster {cluster_id}")
        legend_handles.append(Patch(facecolor=colors[cluster_id % len(colors)],
                                     edgecolor="white", label=label))
    if len(unmatched) > 0:
        legend_handles.append(Patch(facecolor="#E0E0E0", edgecolor="#CCCCCC",
                                     label="Unassigned"))

    ax.legend(handles=legend_handles, loc="lower left", fontsize=9,
              framealpha=0.9, title="Cluster")
    ax.set_title(f"Healthshed Clusters (K-Means, k={k})", fontsize=14)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")

    plt.tight_layout()
    save_figure(fig, "clustering_map.pdf")
    print("  Saved cluster map")


def run_h9(df, cluster_df, k):
    """H9: Context predicts health beyond individual predictors."""
    print("\n" + "=" * 70)
    print("H9: Contextual Clusters as Predictors of Health")
    print("=" * 70)

    df_merged = df.merge(cluster_df, on="fs_uid", how="inner")

    # Create cluster dummies (as float for statsmodels compatibility)
    cluster_dummies = pd.get_dummies(df_merged["cluster"], prefix="cluster", drop_first=True, dtype=float)
    dummy_cols = list(cluster_dummies.columns)
    df_merged = pd.concat([df_merged, cluster_dummies], axis=1)

    diseases = ["malaria_rate", "diarrhea_rate", "ari_rate", "malnutrition_rate"]
    base_controls = ["iwi", "annual_mean_temp", "population_density"]

    results = []
    for disease in diseases:
        # Model A: without cluster dummies
        model_a = run_ols(df_merged, disease, base_controls)
        # Model B: with cluster dummies
        model_b = run_ols(df_merged, disease, base_controls + dummy_cols)

        # F-test for joint significance of dummies
        r2_a = model_a.rsquared
        r2_b = model_b.rsquared
        n = int(model_b.nobs)
        p_a = len(base_controls) + 1  # +const
        p_b = len(base_controls) + len(dummy_cols) + 1
        df_num = p_b - p_a
        df_den = n - p_b
        if df_den > 0 and (1 - r2_b) > 0:
            f_stat = ((r2_b - r2_a) / df_num) / ((1 - r2_b) / df_den)
            from scipy.stats import f as f_dist
            f_pvalue = 1 - f_dist.cdf(f_stat, df_num, df_den)
        else:
            f_stat, f_pvalue = np.nan, np.nan

        results.append({
            "outcome": disease.replace("_rate", "").title(),
            "r2_without": r2_a,
            "r2_with": r2_b,
            "delta_r2": r2_b - r2_a,
            "f_stat": f_stat,
            "f_pvalue": f_pvalue,
        })
        print(f"\n  {disease}:")
        print(f"    R² without clusters: {r2_a:.4f}")
        print(f"    R² with clusters:    {r2_b:.4f}")
        print(f"    ΔR²: {r2_b - r2_a:.4f}")
        print(f"    F-test: F={f_stat:.2f}, p={f_pvalue:.4f}")

    # LaTeX table
    result_df = pd.DataFrame(results)
    tex_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        f"\\caption{{H9: Incremental predictive power of environmental-infrastructural clusters (K-Means, k={k}).}}",
        r"\label{tab:h9_clusters}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Outcome & $R^2$ (base) & $R^2$ (+ clusters) & $\Delta R^2$ & F-test $p$ \\",
        r"\midrule",
    ]
    for _, row in result_df.iterrows():
        stars = "***" if row["f_pvalue"] < 0.001 else ("**" if row["f_pvalue"] < 0.01 else ("*" if row["f_pvalue"] < 0.05 else ""))
        tex_lines.append(
            f"{row['outcome']} & {row['r2_without']:.4f} & {row['r2_with']:.4f} & "
            f"{row['delta_r2']:.4f} & {row['f_pvalue']:.4f}{stars} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    outpath = FIGURES_DIR / "h9_cluster_predictive_table.tex"
    with open(outpath, "w") as f:
        f.write("\n".join(tex_lines))
    print(f"\n  Saved: {outpath}")

    print("✅ H9 complete")


def run_h10(df, cluster_df, k):
    """H10: Wealth-health relationship varies by cluster."""
    print("\n" + "=" * 70)
    print("H10: Wealth–Health Relationship by Cluster")
    print("=" * 70)

    df_merged = df.merge(cluster_df, on="fs_uid", how="inner")
    diseases = {
        "malaria_rate": "Malaria",
        "diarrhea_rate": "Diarrhea",
        "ari_rate": "ARI",
        "malnutrition_rate": "Malnutrition",
    }
    controls = ["annual_mean_temp", "population_density"]

    all_results = []
    for disease, label in diseases.items():
        print(f"\n  {label}:")
        for cluster_id in sorted(df_merged["cluster"].unique()):
            sub = df_merged[df_merged["cluster"] == cluster_id]
            if len(sub.dropna(subset=[disease, "iwi"] + controls)) < 30:
                print(f"    Cluster {cluster_id}: insufficient data (n={len(sub)})")
                continue
            model = run_ols(sub, disease, ["iwi"] + controls)
            coef = model.params.get("iwi", np.nan)
            se = model.bse.get("iwi", np.nan)
            pval = model.pvalues.get("iwi", np.nan)
            all_results.append({
                "disease": label, "cluster": cluster_id,
                "iwi_coef": coef, "iwi_se": se, "iwi_p": pval,
                "r2": model.rsquared, "n": int(model.nobs),
            })
            stars = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else ""))
            print(f"    Cluster {cluster_id}: IWI={coef:.3f}{stars} (SE={se:.3f}), "
                  f"R²={model.rsquared:.4f}, n={int(model.nobs)}")

    if not all_results:
        print("  ERROR: No results produced!")
        return

    res_df = pd.DataFrame(all_results)

    # Coefficient comparison plot
    n_diseases = len(diseases)
    fig, axes = plt.subplots(1, n_diseases, figsize=(4 * n_diseases, 5))
    if n_diseases == 1:
        axes = [axes]
    colors = plt.cm.Set2(np.linspace(0, 1, k))
    for idx, (disease, label) in enumerate(diseases.items()):
        ax = axes[idx]
        sub = res_df[res_df["disease"] == label]
        x = np.arange(len(sub))
        bars = ax.bar(x, sub["iwi_coef"], yerr=1.96 * sub["iwi_se"],
                      color=[colors[c] for c in sub["cluster"]],
                      capsize=4, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"C{c}" for c in sub["cluster"]])
        ax.set_xlabel("Cluster")
        ax.set_ylabel("IWI Coefficient")
        ax.set_title(label)
        ax.axhline(y=0, color="k", linewidth=0.5)
        # Add significance markers
        for i, (_, row) in enumerate(sub.iterrows()):
            if row["iwi_p"] < 0.05:
                marker = "***" if row["iwi_p"] < 0.001 else "**" if row["iwi_p"] < 0.01 else "*"
                ax.annotate(marker, (i, row["iwi_coef"] + 1.96 * row["iwi_se"]),
                           ha="center", fontsize=10, color="red")

    plt.suptitle(f"H10: IWI Coefficient by Cluster (K-Means, k={k})", fontsize=13, y=1.02)
    plt.tight_layout()
    save_figure(fig, "h10_cluster_stratified_coefs.pdf")

    # LaTeX table
    tex_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        f"\\caption{{H10: Cluster-stratified IWI coefficients (K-Means, k={k}).}}",
        r"\label{tab:h10_stratified}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Disease & Cluster & IWI coef. & SE & $p$-value & $R^2$ \\",
        r"\midrule",
    ]
    for _, row in res_df.iterrows():
        stars = "***" if row["iwi_p"] < 0.001 else "**" if row["iwi_p"] < 0.01 else "*" if row["iwi_p"] < 0.05 else ""
        tex_lines.append(
            f"{row['disease']} & C{row['cluster']} & {row['iwi_coef']:.3f}{stars} & "
            f"{row['iwi_se']:.3f} & {row['iwi_p']:.4f} & {row['r2']:.4f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    outpath = FIGURES_DIR / "h10_stratified_table.tex"
    with open(outpath, "w") as f:
        f.write("\n".join(tex_lines))
    print(f"\n  Saved: {outpath}")

    print("✅ H10 complete")


def main():
    df = pd.read_csv(HEALTHSHED_DATASET)
    cluster_df, k = run_clustering(df)
    run_h9(df, cluster_df, k)
    run_h10(df, cluster_df, k)

if __name__ == "__main__":
    main()
