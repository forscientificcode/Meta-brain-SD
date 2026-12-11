import argparse
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def load_ortholog_map(ortho_path: Path):
    df = pd.read_csv(ortho_path, sep=None, engine='python')
    tx_col = [c for c in df.columns if 'transcript' in c.lower()][0]
    human_sym_col = [
        c for c in df.columns
        if 'human' in c.lower() and ('name' in c.lower() or 'symbol' in c.lower())
    ][0]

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map mouse cluster and background transcripts to human HGNC symbols.")
    parser.add_argument("--orthologs", type=Path, default=DATA_DIR / "external" / "mouse_human_orthologs.txt")
    parser.add_argument("--background-deseq", type=Path, default=RESULTS_DIR / "01_combined" / "combined_deseq_ALL.csv")
    parser.add_argument("--clustering-dir", type=Path, default=RESULTS_DIR / "04_clustering")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "07_human_orthologs")
    args = parser.parse_args()
    main(args.orthologs, args.background_deseq, args.clustering_dir, args.output_dir)




