import argparse
import warnings
from pathlib import Path
import matplotlib.patheffects as PathEffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

warnings.filterwarnings("ignore")
plt.close('all')

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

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


def compute_whisker_limits(df_lfc):
    global_min, global_max = float('inf'), float('-inf')
    for col in df_lfc.columns:
        vals = df_lfc[col].dropna()
        if len(vals) == 0:
            continue
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        lower_whisker = vals[vals >= (q1 - 1.5 * iqr)].min()
        upper_whisker = vals[vals <= (q3 + 1.5 * iqr)].max()
        global_min = min(global_min, lower_whisker)
        global_max = max(global_max, upper_whisker)
    if global_min == float('inf'):
        return -2.5, 2.5
    margin = (global_max - global_min) * 0.12
    return global_min - margin, global_max + margin
def plot_k_folder(k_dir: Path, out_dir: Path):
    k_name = k_dir.name
    cluster_dirs = sorted(
        [d for d in k_dir.iterdir() if d.is_dir() and d.name.startswith("cluster")],
        key=lambda x: int(x.name.replace("cluster", ""))
    )
    if not cluster_dirs:
        return

    k_value = len(cluster_dirs)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [+] Plotting {k_name} ({k_value} clusters)...")

    cluster_dfs = []
    for c_dir in cluster_dirs:
        csv_path = c_dir / "sub_genes_input.csv"
        if csv_path.exists():
            sub_df = pd.read_csv(csv_path)
            sub_df['Cluster_Num'] = int(c_dir.name.replace("cluster", ""))
            cluster_dfs.append(sub_df)

    if not cluster_dfs:
        return

    full_df = pd.concat(cluster_dfs, ignore_index=True)
    time_columns = [col for col in full_df.columns if 'lfc' in col.lower()]
    clean_time_labels = [
        col.replace('LFC_', '').replace('_LFC', '').replace('lfc_', '').replace('_lfc', '')
        for col in time_columns
    ]

    X_df = full_df[time_columns].apply(pd.to_numeric, errors='coerce').fillna(0)
    y_min, y_max = compute_whisker_limits(X_df)

    # 1. Scaled temporal expression profiles
    grid_size = int(np.ceil(np.sqrt(k_value)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(14, 12), sharey=True)
    if k_value == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    sns.set_theme(style="ticks")

    for idx in range(k_value):
        ax = axes[idx]
        cl_num = idx + 1
        c_data = X_df[full_df['Cluster_Num'] == cl_num]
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
        ax.set_ylim(y_min, y_max)
        ax.set_title(f'Cluster {cl_num} (N: {len(c_data)})', fontsize=11, fontweight='bold')
        ax.grid(axis='y', linestyle=':', alpha=0.5)

    for j in range(k_value, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.savefig(out_dir / f"profiles_scaled_{k_name}.tiff", dpi=600)
    plt.savefig(out_dir / f"profiles_scaled_{k_name}{VECTOR_EXT}", bbox_inches='tight')
    plt.close(fig)

    # 2. Reuse saved UMAP coordinates from step 04 (or compute deterministically if absent)
    embedding = None
    if 'UMAP_1' in full_df.columns and 'UMAP_2' in full_df.columns:
        embedding = full_df[['UMAP_1', 'UMAP_2']].values
    elif HAS_UMAP and len(X_df) > 15:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, n_jobs=1, init='random')
        embedding = reducer.fit_transform(X_df.values)

    if embedding is not None:
        cluster_labels = full_df['Cluster_Num'].values - 1

        fig_u, ax_u = plt.subplots(figsize=(9, 7))
        sns.set_theme(style="whitegrid")
        d_cmap = plt.colormaps.get_cmap('tab20' if k_value > 9 else 'Set1')

        scatter = ax_u.scatter(
            embedding[:, 0], embedding[:, 1], c=cluster_labels, cmap=d_cmap,
            s=14, alpha=0.75, edgecolors='none', zorder=1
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

        ax_u.set_title(f'UMAP Projection - {k_name}', fontsize=12, fontweight='bold')
        ax_u.set_xlabel('UMAP 1')
        ax_u.set_ylabel('UMAP 2')
        legend_labels = [f"Cluster {i + 1} (N={np.sum(cluster_labels == i)})" for i in range(k_value)]
        ax_u.legend(
            handles=scatter.legend_elements()[0], labels=legend_labels,
            title="Clusters", loc="best", fontsize=9
        )

        plt.tight_layout()
        plt.savefig(out_dir / f"umap_large_{k_name}.tiff", dpi=600)
        plt.savefig(out_dir / f"umap_large_{k_name}{VECTOR_EXT}", bbox_inches='tight')
        plt.close(fig_u)


def main(input_base_dir: Path, output_base_dir: Path):
    if not input_base_dir.exists():
        print(f"[Error] Clustering directory not found: {input_base_dir}")
        return

    k_dirs = sorted(
        [d for d in input_base_dir.iterdir() if d.is_dir() and d.name.startswith("K_")],
        key=lambda x: int(x.name.replace("K_", ""))
    )
    if not k_dirs:
        print(f"[Error] No K_* folders found in {input_base_dir}")
        return

    print(f"[*] Found {len(k_dirs)} clustering partitions to visualize.")
    for k_dir in k_dirs:
        plot_k_folder(k_dir, output_base_dir / k_dir.name)

    print(f"\n[Success] Scaled cluster plots saved to {output_base_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate publication-ready cluster profile and UMAP plots.")
    parser.add_argument("--input-dir", type=Path, default=RESULTS_DIR / "04_clustering")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "05_cluster_plots")
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)


