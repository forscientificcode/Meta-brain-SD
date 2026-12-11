import argparse
import warnings
from pathlib import Path
import matplotlib.patheffects as PathEffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import skfuzzy as fuzz
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from statsmodels.stats.multicomp import pairwise_tukeyhsd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

warnings.filterwarnings("ignore")
plt.close('all')

# Publication-ready MDPI figure styling
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'

VECTOR_EXT = '.pdf'


def process_and_save_structure(
    k_value,
    folder_name,
    current_output_dir,
    df,
    X_df,
    time_columns,
    clean_time_labels,
    results_u_matrix,
    embedding
):
    print(f"[+] Exporting structure for K = {k_value} into '{folder_name}'...")
    root_dir = current_output_dir / folder_name
    root_dir.mkdir(parents=True, exist_ok=True)

    u_matrix = results_u_matrix[k_value]
    raw_cluster_labels = np.argmax(u_matrix, axis=0)
    max_membership = np.max(u_matrix, axis=0)

    target_col = time_columns[1] if len(time_columns) >= 2 else time_columns[0]
    target_label = clean_time_labels[1] if len(time_columns) >= 2 else clean_time_labels[0]

    raw_cluster_medians = []
    for cl_id in range(k_value):
        c_idx = np.where(raw_cluster_labels == cl_id)
        med_val = X_df[target_col].iloc[c_idx].median() if len(c_idx[0]) > 0 else 0.0
        raw_cluster_medians.append(med_val)

    sort_order = np.argsort(raw_cluster_medians)
    mapping = {orig_idx: new_idx for new_idx, orig_idx in enumerate(sort_order)}
    cluster_labels = np.array([mapping[label] for label in raw_cluster_labels])

    # Statistical report (One-way ANOVA + Tukey HSD)
    stat_report_path = root_dir / "statistical_report.txt"
    with open(stat_report_path, "w", encoding="utf-8") as f:
        f.write("=====================================================================\n")
        f.write(f"STATISTICAL REPORT OF CLUSTER EXPRESSION PROFILES (K = {k_value})\n")
        f.write(f"Ordered by ascending median LFC at time point: {target_label}\n")
        f.write("=====================================================================\n\n")

        for col, label in zip(time_columns, clean_time_labels):
            f.write(f"\nTIME POINT: {label} (Column: {col})\n")
            groups_data, group_names = [], []
            for cl_id in range(k_value):
                c_idx = np.where(cluster_labels == cl_id)
                vals = X_df[col].iloc[c_idx].values
                if len(vals) > 0:
                    groups_data.append(vals)
                    group_names.append(cl_id + 1)

            if len(groups_data) < 2:
                f.write("Insufficient groups for ANOVA.\n")
                continue

            f_stat, p_val = stats.f_oneway(*groups_data)
            f.write(f"One-way ANOVA: F-statistic = {f_stat:.4f}, p-value = {p_val:.4e}\n")

            if p_val < 0.05:
                f.write("-> RESULT: Differences are STATISTICALLY SIGNIFICANT (p < 0.05).\n")
                all_vals = np.concatenate(groups_data)
                all_labels = np.concatenate([[f"Cluster_{g}"] * len(groups_data[i]) for i, g in enumerate(group_names)])
                tukey = pairwise_tukeyhsd(endog=all_vals, groups=all_labels, alpha=0.05)
                f.write(str(tukey.summary()) + "\n")
            else:
                f.write("-> RESULT: Differences are not significant (p >= 0.05).\n")
            f.write("-" * 70 + "\n")

    # Temporal expression profiles
    grid_size = int(np.ceil(np.sqrt(k_value)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(14, 12), sharey=True)
    if k_value == 2:
        axes = np.array([axes])
    axes = axes.flatten()
    sns.set_theme(style="ticks")

    for cl_id in range(k_value):
        ax = axes[cl_id]
        c_idx = np.where(cluster_labels == cl_id)
        c_data = X_df.iloc[c_idx]
        if len(c_data) == 0:
            continue

        n_l = min(300, len(c_data))
        for _, r in c_data.sample(n=n_l, random_state=42).iterrows():
            ax.plot(clean_time_labels, r.values, color='lightgray', alpha=0.25, linewidth=0.8, zorder=1)

        p_data = c_data.melt(var_name='Time', value_name='LFC')
        p_data['Time'] = (
            p_data['Time']
            .str.replace('LFC_', '').str.replace('_LFC', '')
            .str.replace('lfc_', '').str.replace('_lfc', '')
        )
        colors = ['#E64B35' if m > 0 else '#4DBBD5' for m in c_data.median()]

        sns.boxplot(
            data=p_data, x='Time', y='LFC', hue='Time', order=clean_time_labels, ax=ax, palette=colors,
            showfliers=False, width=0.4, zorder=2, legend=False,
            boxprops=dict(alpha=0.85, edgecolor='black', linewidth=1.1),
            whiskerprops=dict(color='black', linewidth=1.1),
            medianprops=dict(color='white', linewidth=1.8)
        )
        ax.axhline(0, color='#333333', linestyle='--', linewidth=1.2, alpha=0.8)
        ax.set_ylim(-2.5, 2.5)
        ax.set_title(f'Cluster {cl_id + 1} (N: {len(c_data)})', fontsize=11, fontweight='bold')
        ax.grid(axis='y', linestyle=':', alpha=0.5)

    for j in range(k_value, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(root_dir / f"profiles_K_{k_value}.tiff", dpi=600)
    plt.savefig(root_dir / f"profiles_K_{k_value}{VECTOR_EXT}", bbox_inches='tight')
    plt.close(fig)

    # UMAP projection (computed on identical X_raw feature space)
    if HAS_UMAP and embedding is not None:
        fig_u, ax_u = plt.subplots(figsize=(9, 7))
        sns.set_theme(style="whitegrid")
        d_cmap = plt.colormaps.get_cmap('tab20' if k_value > 9 else 'Set1')

        scatter = ax_u.scatter(
            embedding[:, 0], embedding[:, 1], c=cluster_labels, cmap=d_cmap,
            s=4, alpha=0.7, edgecolors='none', zorder=1
        )

        for cl_id in range(k_value):
            c_idx = np.where(cluster_labels == cl_id)
            if len(c_idx[0]) == 0:
                continue
            x_coord, y_coord = np.median(embedding[c_idx, 0]), np.median(embedding[c_idx, 1])
            txt = ax_u.text(
                x_coord, y_coord, str(cl_id + 1), fontsize=13, fontweight='bold',
                color='black', ha='center', va='center', zorder=2
            )
            txt.set_path_effects([PathEffects.withStroke(linewidth=3, foreground='white')])

        ax_u.set_title(f'UMAP Projection - K = {k_value}', fontsize=12, fontweight='bold')
        ax_u.set_xlabel('UMAP 1')
        ax_u.set_ylabel('UMAP 2')
        legend_labels = [f"Cluster {i + 1} (N={np.sum(cluster_labels == i)})" for i in range(k_value)]
        ax_u.legend(
            handles=scatter.legend_elements()[0], labels=legend_labels,
            title="Clusters", loc="best", fontsize=9
        )

        plt.tight_layout()
        plt.savefig(root_dir / f"umap_K_{k_value}.tiff", dpi=600)
        plt.savefig(root_dir / f"umap_K_{k_value}{VECTOR_EXT}", bbox_inches='tight')
        plt.close(fig_u)

    # Export per-cluster gene tables with deterministic UMAP coordinates & membership probability
    df_export = df.copy()
    df_export['Membership_Prob'] = max_membership
    if embedding is not None:
        df_export['UMAP_1'] = embedding[:, 0]
        df_export['UMAP_2'] = embedding[:, 1]

    for cl_id in range(k_value):
        display_id = cl_id + 1
        sub_cluster_dir = root_dir / f"cluster{display_id}"
        sub_cluster_dir.mkdir(parents=True, exist_ok=True)
        df_sub = df_export[cluster_labels == cl_id].copy()
        df_sub[f'Cluster_ID_K_{k_value}'] = display_id
        df_sub.to_csv(sub_cluster_dir / "sub_genes_input.csv", index=False, sep=",")
def main(input_file: Path, current_output_dir: Path, max_k: int):
    if not input_file.exists():
        raise FileNotFoundError(f"[Error] Input file not found: '{input_file}'. Run previous pipeline steps first.")

    current_output_dir.mkdir(parents=True, exist_ok=True)
    cluster_range = list(range(2, max_k + 1))

    print(f"[*] Reading input file: {input_file}")
    df = pd.read_csv(input_file, sep=None, engine='python')
    df.columns = df.columns.str.strip()
    time_columns = [col for col in df.columns if 'lfc' in col.lower()]
    clean_time_labels = [
        col.replace('LFC_', '').replace('_LFC', '').replace('lfc_', '').replace('_lfc', '')
        for col in time_columns
    ]

    if len(time_columns) == 0:
        raise ValueError("[Error] No LFC columns detected in input table.")

    X_df = df[time_columns].apply(pd.to_numeric, errors='coerce').fillna(0)
    X_raw = X_df.values

    # Compute UMAP on the exact same unscaled LFC matrix used by Fuzzy C-Means
    embedding = None
    if HAS_UMAP:
        print("[2/5] Computing deterministic UMAP coordinates on LFC matrix...")
        reducer = umap.UMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=2,
            random_state=42,
            n_jobs=1,
            init='random'
        )
        embedding = reducer.fit_transform(X_raw)

    fpc_scores, elbow_scores, silhouette_scores = [], [], []
    results_u_matrix = {}

    print(f"[3/5] Running Fuzzy C-Means optimization (K = 2..{max_k}, 20 K-Means++ restarts per K)...")
    for n_clusters in cluster_range:
        best_jm = float('inf')
        best_u = None
        best_fpc = None

        for run in range(20):
            km = KMeans(n_clusters=n_clusters, init='k-means++', n_init=1, max_iter=1, random_state=42 + run)
            km.fit(X_raw)
            init_centers = km.cluster_centers_

            dists = cdist(X_raw, init_centers, metric='euclidean')
            dists = np.fmax(dists, 1e-10)

            inv_dists = 1.0 / (dists ** (2.0 / (1.5 - 1.0)))
            init_u = inv_dists.T / inv_dists.sum(axis=1)

            cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                data=X_raw.T, c=n_clusters, m=1.5, error=0.005, maxiter=1000,
                init=init_u, metric='euclidean'
            )

            if jm[-1] < best_jm:
                best_jm = jm[-1]
                best_u = u.copy()
                best_fpc = fpc

        fpc_scores.append(best_fpc)
        elbow_scores.append(best_jm)
        results_u_matrix[n_clusters] = best_u.copy()

        cluster_labels = np.argmax(best_u, axis=0)
        # Consistent Euclidean metric on X_raw matching FCM distance space
        sil = silhouette_score(X_raw, cluster_labels, metric='euclidean') if len(np.unique(cluster_labels)) > 1 else 0
        silhouette_scores.append(sil)

    pd.DataFrame({
        'K': cluster_range,
        'Objective_Jm': elbow_scores,
        'Silhouette_Score': silhouette_scores,
        'FPC_Score': fpc_scores
    }).to_csv(current_output_dir / "clustering_metrics_summary.csv", index=False)

    for k in cluster_range:
        process_and_save_structure(
            k_value=k,
            folder_name=f"K_{k}",
            current_output_dir=current_output_dir,
            df=df,
            X_df=X_df,
            time_columns=time_columns,
            clean_time_labels=clean_time_labels,
            results_u_matrix=results_u_matrix,
            embedding=embedding
        )

    fig, ax_elbow = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(right=0.75)
    ax_sil, ax_fpc = ax_elbow.twinx(), ax_elbow.twinx()
    ax_fpc.spines['right'].set_position(('outward', 60))

    color_elbow, color_sil, color_fpc = '#E64B35', '#4DBBD5', '#00A087'
    p1, = ax_elbow.plot(cluster_range, elbow_scores, marker='s', color=color_elbow, linewidth=1.8, label='Elbow Method (Jm)')
    ax_elbow.set_xlabel('Number of Clusters (K)', fontweight='bold')
    ax_elbow.set_ylabel('Elbow: Objective Function Value (Jm)', color=color_elbow, fontweight='bold')
    ax_elbow.tick_params(axis='y', labelcolor=color_elbow)
    ax_elbow.set_xticks(cluster_range)
    ax_elbow.grid(True, linestyle=':', alpha=0.6)

    p2, = ax_sil.plot(cluster_range, silhouette_scores, marker='^', color=color_sil, linewidth=1.8, label='Silhouette Score')
    ax_sil.set_ylabel('Silhouette Score', color=color_sil, fontweight='bold')
    ax_sil.tick_params(axis='y', labelcolor=color_sil)

    p3, = ax_fpc.plot(cluster_range, fpc_scores, marker='o', color=color_fpc, linewidth=1.8, label='FPC Score')
    ax_fpc.set_ylabel('FPC Score', color=color_fpc, fontweight='bold')
    ax_fpc.tick_params(axis='y', labelcolor=color_fpc)

    lines = [p1, p2, p3]
    ax_elbow.legend(lines, [l.get_label() for l in lines], loc='upper right', frameon=True, facecolor='white', edgecolor='none')
    plt.title('Comprehensive Cluster Optimization Log', fontsize=12, fontweight='bold', pad=15)

    plt.savefig(current_output_dir / "metrics_optimization_log.tiff", dpi=600)
    plt.savefig(current_output_dir / f"metrics_optimization_log{VECTOR_EXT}", bbox_inches='tight')
    plt.close()

    print(f"\n[Success] Clustering pipeline completed! Results saved to '{current_output_dir}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid K-Means++ / Fuzzy C-Means clustering of LFC profiles.")
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=RESULTS_DIR / "03_outliers" / "combined_deseq_padj_0.05_LFC_1.0_noout.csv",
        help="Input CSV file (default: cortex threshold |LFC| >= 1.0)"
    )
    parser.add_argument("--output-dir", "-o", type=Path, default=RESULTS_DIR / "04_clustering", help="Output directory")
    parser.add_argument("--max-k", type=int, default=15, help="Maximum number of clusters K (default: 15)")
    args = parser.parse_args()
    main(args.input, args.output_dir, args.max_k)
