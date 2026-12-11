import argparse
import re
from pathlib import Path
import gseapy as gp
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

# Parameters matching Materials and Methods
TOP_N_TERMS = 35
TOP_N_REDUNDANCY = 8
JACCARD_THRESHOLD = 0.1
PADJ_THRESHOLD = 0.05

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42


def load_transcript_to_symbol_map(ann_path: Path):
    df_ann = pd.read_csv(ann_path, sep=None, engine='python')
    tx_col = [c for c in df_ann.columns if 'transcript' in c.lower()][0]
    sym_col = [c for c in df_ann.columns if 'name' in c.lower() or 'symbol' in c.lower()][0]

    df_ann[tx_col] = (
        df_ann[tx_col].astype(str).str.strip()
        .str.replace('transcript:', '', regex=False)
        .str.split('.').str[0]
    )
    df_ann = df_ann.dropna(subset=[sym_col])
    df_ann = df_ann[df_ann[sym_col].astype(str).str.strip() != '']
    return dict(zip(df_ann[tx_col], df_ann[sym_col].astype(str).str.strip()))


def build_custom_background(bg_deseq_path: Path, tx_to_sym: dict):
    df_bg = pd.read_csv(bg_deseq_path)
    tx_ids = (
        df_bg['Transcript'].astype(str).str.strip()
        .str.replace('transcript:', '', regex=False)
        .str.split('.').str[0]
    )
    bg_genes = {tx_to_sym[tx] for tx in tx_ids if tx in tx_to_sym}
    return sorted(list(bg_genes))


def parse_gmt(gmt_path: Path):
    gene_sets = {}
    with open(gmt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                term_name = parts[0]
                genes = {g.strip() for g in parts[2:] if g.strip()}
                gene_sets[term_name] = genes
    return gene_sets


def reduce_go_redundancy(cluster_results: dict, out_prefix: str, title: str):
    """
    Builds a binary gene-presence matrix from top 8 significant pathways per sub-cluster,
    computes pairwise Jaccard distances, and runs complete-linkage hierarchical clustering.
    """
    selected_rows = []
    for cl_name, df_sig in sorted(cluster_results.items()):
        top8 = df_sig.sort_values('Adjusted P-value').head(TOP_N_REDUNDANCY)
        for _, row in top8.iterrows():
            clean_term = re.sub(r'\s*\(GO:\d+\)', '', str(row['Term']))
            label = f"[{cl_name}] {clean_term}"
            genes = {g.strip() for g in str(row['Genes']).split(';') if g.strip()}
            selected_rows.append((label, str(row['Term']), float(row['Adjusted P-value']), genes))

    if len(selected_rows) < 2:
        return

    all_genes = sorted(list({g for _, _, _, genes in selected_rows for g in genes}))
    matrix = np.zeros((len(selected_rows), len(all_genes)), dtype=int)
    gene_idx = {g: i for i, g in enumerate(all_genes)}

    for r_idx, (_, _, _, genes) in enumerate(selected_rows):
        for g in genes:
            matrix[r_idx, gene_idx[g]] = 1

    dist_condensed = pdist(matrix, metric='jaccard')
    Z = linkage(dist_condensed, method='complete')
    term_clusters = fcluster(Z, t=0.7, criterion='distance')

    summary_df = pd.DataFrame({
        'Cluster_Term_Label': [r[0] for r in selected_rows],
        'Original_GO_Term': [r[1] for r in selected_rows],
        'Adjusted_P_value': [r[2] for r in selected_rows],
        'Hierarchical_Group': term_clusters
    })
    summary_df.to_csv(f"{out_prefix}_top8_hierarchical_groups.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, max(5, len(selected_rows) * 0.25)))
    dendrogram(
        Z,
        labels=[r[0] for r in selected_rows],
        orientation='right',
        color_threshold=0.7,
        leaf_font_size=8,
        ax=ax
    )
    ax.set_xlabel('Jaccard Distance (Complete Linkage)', fontweight='bold')
    ax.set_title(title, fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_top8_dendrogram.tiff", dpi=600)
    plt.savefig(f"{out_prefix}_top8_dendrogram.pdf", bbox_inches='tight')
    plt.close(fig)
def draw_enrichment_network(df_sig, out_prefix, title):
    top_df = df_sig.sort_values('Adjusted P-value').head(TOP_N_TERMS).copy()
    if len(top_df) < 2:
        return

    G = nx.Graph()
    term_genes = {}

    for _, row in top_df.iterrows():
        term = re.sub(r'\s*\(GO:\d+\)', '', str(row['Term']))
        genes = set(str(row['Genes']).split(';'))
        term_genes[term] = genes
        padj = max(float(row['Adjusted P-value']), 1e-300)
        G.add_node(term, size=len(genes), neg_log_p=-np.log10(padj))

    terms = list(term_genes.keys())
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            g1, g2 = term_genes[terms[i]], term_genes[terms[j]]
            union_len = len(g1 | g2)
            if union_len > 0:
                jaccard = len(g1 & g2) / union_len
                if jaccard >= JACCARD_THRESHOLD:
                    G.add_edge(terms[i], terms[j], weight=jaccard)

    fig, ax = plt.subplots(figsize=(11, 9))
    pos = nx.spring_layout(G, k=1.2, iterations=150, seed=42)

    edges = G.edges(data=True)
    if edges:
        weights = [d['weight'] * 3.0 for _, _, d in edges]
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.45, edge_color='#888888', ax=ax)

    nodes = list(G.nodes(data=True))
    node_sizes = [d['size'] * 35 + 120 for _, d in nodes]
    node_colors = [d['neg_log_p'] for _, d in nodes]

    sc = nx.draw_networkx_nodes(
        G, pos, node_size=node_sizes, node_color=node_colors,
        cmap=plt.cm.YlOrRd, edgecolors='black', linewidths=1.0, ax=ax
    )
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold', ax=ax)

    cbar = plt.colorbar(sc, ax=ax, shrink=0.7)
    cbar.set_label('-log10(Padj)', fontweight='bold')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"{out_prefix}.tiff", dpi=600)
    plt.savefig(f"{out_prefix}.pdf", bbox_inches='tight')
    plt.close(fig)


def main(clustering_dir: Path, bg_deseq_file: Path, annotation_file: Path, gmt_file: Path, output_base_dir: Path):
    for req_file in [bg_deseq_file, annotation_file, gmt_file]:
        if not req_file.exists():
            raise FileNotFoundError(f"[Error] Required file not found: {req_file}")

    tx_to_sym = load_transcript_to_symbol_map(annotation_file)
    background_genes = build_custom_background(bg_deseq_file, tx_to_sym)
    bg_set = set(background_genes)
    N_bg = len(bg_set)
    gmt_dict = parse_gmt(gmt_file)
    print(f"[*] Loaded custom background: {N_bg} expressed genes | GO terms: {len(gmt_dict)}")

    k_dirs = sorted(
        [d for d in clustering_dir.iterdir() if d.is_dir() and d.name.startswith("K_")],
        key=lambda x: int(x.name.replace("K_", ""))
    )

    for k_dir in k_dirs:
        k_out = output_base_dir / k_dir.name
        k_out.mkdir(parents=True, exist_ok=True)
        print(f"[*] Running GO ORA for {k_dir.name}...")

        cluster_dirs = sorted(
            [d for d in k_dir.iterdir() if d.is_dir() and d.name.startswith("cluster")],
            key=lambda x: int(x.name.replace("cluster", ""))
        )

        k_sig_results = {}
        for c_dir in cluster_dirs:
            sub_csv = c_dir / "sub_genes_input.csv"
            if not sub_csv.exists():
                continue

            df_sub = pd.read_csv(sub_csv)
            tx_ids = (
                df_sub['Transcript'].astype(str).str.strip()
                .str.replace('transcript:', '', regex=False)
                .str.split('.').str[0]
            )
            cluster_genes = sorted(list({tx_to_sym[tx] for tx in tx_ids if tx in tx_to_sym and tx_to_sym[tx] in bg_set}))
            n_cluster = len(cluster_genes)

            out_csv = k_out / f"{c_dir.name}_GO_enrichment.csv"
            if n_cluster < 3:
                pd.DataFrame(columns=['Term', 'Overlap', 'P-value', 'Adjusted P-value', 'Fold_Enrichment', 'Genes']).to_csv(out_csv, index=False)
                continue

            enr = gp.enrichr(
                gene_list=cluster_genes,
                gene_sets=gmt_dict,
                background=background_genes,
                outdir=None,
                cutoff=1.0
            )
            res_df = enr.results.copy()

            fe_values = []
            for _, row in res_df.iterrows():
                k_val, m_val = map(int, str(row['Overlap']).split('/'))
                fe = (k_val / n_cluster) / (m_val / N_bg) if (n_cluster > 0 and m_val > 0) else 0.0
                fe_values.append(fe)
            res_df['Fold_Enrichment'] = fe_values

            sig_df = res_df[res_df['Adjusted P-value'] < PADJ_THRESHOLD].sort_values('Adjusted P-value')
            sig_df.to_csv(out_csv, index=False)

            if not sig_df.empty:
                k_sig_results[c_dir.name] = sig_df

            if len(sig_df) >= 2:
                draw_enrichment_network(
                    sig_df,
                    str(k_out / f"{c_dir.name}_enrichment_map"),
                    f"GO Enrichment Map - {k_dir.name} {c_dir.name} (Padj < {PADJ_THRESHOLD})"
                )

        if k_sig_results:
            reduce_go_redundancy(
                k_sig_results,
                str(k_out / f"{k_dir.name}_GO_redundancy"),
                f"GO Term Hierarchical Clustering (Top 8/Cluster) - {k_dir.name}"
            )

    print(f"\n[Success] GO Enrichment analysis completed. Results saved to {output_base_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GO Over-Representation Analysis and Enrichment Maps.")
    parser.add_argument("--clustering-dir", type=Path, default=RESULTS_DIR / "04_clustering")
    parser.add_argument("--background-deseq", type=Path, default=RESULTS_DIR / "01_combined" / "combined_deseq_ALL.csv")
    parser.add_argument("--annotation", type=Path, default=DATA_DIR / "annotation" / "ensembl_mouse_mapping.csv")
    parser.add_argument("--gmt", type=Path, default=DATA_DIR / "external" / "Mouse_GO_current.gmt")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "06_go_enrichment")
    args = parser.parse_args()
    main(args.clustering_dir, args.background_deseq, args.annotation, args.gmt, args.output_dir)
import argparse
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def load_ortholog_map(ortho_path: Path):
    df = pd.read_csv(ortho_path, sep=None, engine='python')
    tx_col = [c for c in df.columns if 'transcript' in c.lower()][0]
    human_sym_col = [c for c in df.columns if 'human' in c.lower() and ('name' in c.lower() or 'symbol' in c.lower())][0]

    df[tx_col] = (
        df[tx_col].astype(str).str.strip()
        .str.replace('transcript:', '', regex=False)
        .str.split('.').str[0]
    )
    df = df.dropna(subset=[human_sym_col])
    df = df[df[human_sym_col].astype(str).str.strip() != '']
    return dict(zip(df[tx_col], df[human_sym_col].astype(str).str.strip()))


def main(orthologs_file: Path, background_deseq_file: Path, clustering_dir: Path, output_dir: Path):
    if not orthologs_file.exists():
        raise FileNotFoundError(f"[Error] Ortholog mapping file not found: {orthologs_file}")

    output_dir.mkdir(parents=True, exist_ok=True)
    ortho_map = load_ortholog_map(orthologs_file)
    print(f"[*] Loaded {len(ortho_map)} mouse-to-human transcript ortholog mappings.")

    if background_deseq_file.exists():
        df_bg = pd.read_csv(background_deseq_file)
        tx_ids = (
            df_bg['Transcript'].astype(str).str.strip()
            .str.replace('transcript:', '', regex=False)
            .str.split('.').str[0]
        )
        human_bg = sorted(list({ortho_map[tx] for tx in tx_ids if tx in ortho_map}))
        bg_out = output_dir / "human_orthologs_background.txt"
        with open(bg_out, "w", encoding="utf-8") as f:
            f.write("\n".join(human_bg) + "\n")
        print(f"[+] Saved human background gene list ({len(human_bg)} genes) to {bg_out}")

    if clustering_dir.exists():
        for k_dir in sorted(clustering_dir.glob("K_*")):
            k_out = output_dir / k_dir.name
            k_out.mkdir(parents=True, exist_ok=True)
            for c_dir in sorted(k_dir.glob("cluster*")):
                sub_csv = c_dir / "sub_genes_input.csv"
                if not sub_csv.exists():
                    continue
                df_sub = pd.read_csv(sub_csv)
                tx_ids = (
                    df_sub['Transcript'].astype(str).str.strip()
                    .str.replace('transcript:', '', regex=False)
                    .str.split('.').str[0]
                )
                human_genes = sorted(list({ortho_map[tx] for tx in tx_ids if tx in ortho_map}))
                with open(k_out / f"{c_dir.name}_human_orthologs.txt", "w", encoding="utf-8") as f:
                    if human_genes:
                        f.write("\n".join(human_genes) + "\n")

    print(f"[Success] Human ortholog mapping completed. Results saved to {output_dir}")

