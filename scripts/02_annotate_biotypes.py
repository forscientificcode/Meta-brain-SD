import argparse
import glob
import os
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def load_txt_annotation(txt_path: Path):
    print(f"[*] Loading annotation file: {txt_path}...")
    annotation = {}

    if not txt_path.exists():
        print(f"[Error] Annotation file not found: {txt_path}")
        return annotation

    ann_df = pd.read_csv(txt_path, sep='\t', low_memory=False)
    required_cols = ['Parent', 'ID', 'biotype']
    if not all(col in ann_df.columns for col in required_cols):
        print(f"[Error] Annotation file must contain columns: {required_cols}")
        return annotation

    for _, row in ann_df.iterrows():
        clean_tx_id = str(row['ID']).strip().replace('transcript:', '').split('.')[0]
        clean_gene_id = str(row['Parent']).strip().replace('gene:', '').split('.')[0]
        biotype = str(row['biotype']).strip()

        annotation[clean_tx_id] = {
            'Gene_ID': clean_gene_id,
            'Biotype': biotype
        }

    print(f"[+] Indexed {len(annotation)} unique transcripts.")
    return annotation


def main(annotation_txt_path: Path, input_dir: Path, output_dir: Path):
    if not input_dir.exists():
        print(f"[Error] Input directory not found: {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    annotation_map = load_txt_annotation(annotation_txt_path)
    if not annotation_map:
        return

    files_to_process = []
    for pattern in ["*.txt", "*.tsv", "*.csv"]:
        files_to_process.extend(glob.glob(str(input_dir / pattern)))

    files_to_process = [
        f for f in files_to_process
        if Path(f) != annotation_txt_path and not any(
            k in os.path.basename(f) for k in ["_annotated", "_statistics", "_split_biotype", "_pool_"])
    ]

    for file_path in files_to_process:
        file_name = os.path.basename(file_path)
        name_part, ext = os.path.splitext(file_name)
        print(f"[*] Processing: {file_name}")
        sep = ',' if ext == '.csv' else '\t'
        df = pd.read_csv(file_path, sep=sep)

        tx_col = next((c for c in df.columns if 'transcript' in c.lower() or c.lower() == 'id'), df.columns[0])
        df[tx_col] = df[tx_col].astype(str).str.strip().str.replace('transcript:', '', regex=False).str.split('.').str[0]

        df['Gene_ID'] = df[tx_col].map(lambda x: annotation_map.get(x, {}).get('Gene_ID', 'Unknown'))
        df['Biotype'] = df[tx_col].map(lambda x: annotation_map.get(x, {}).get('Biotype', 'unknown_biotype'))

        cols = list(df.columns)
        new_order = [tx_col, 'Gene_ID', 'Biotype'] + [c for c in cols if c not in [tx_col, 'Gene_ID', 'Biotype']]
        df = df[new_order]

        # 1. Full annotated table
        df.to_csv(output_dir / f"{name_part}_annotated.tsv", sep='\t', index=False)

        # 2. Biotype summary statistics
        stats = df['Biotype'].value_counts().reset_index()
        stats.columns = ['Biotype', 'Transcript_Count']
        stats['Percentage'] = (stats['Transcript_Count'] / len(df)) * 100
        stats.to_csv(output_dir / f"{name_part}_biotype_statistics.tsv", sep='\t', index=False)

        # 3. Coding vs Non-coding pools (CSV-ready for downstream clustering)
        coding_df = df[df['Biotype'] == 'protein_coding']
        noncoding_df = df[df['Biotype'] == 'lncRNA']
        coding_df.to_csv(output_dir / f"{name_part}_pool_coding.csv", index=False)
        noncoding_df.to_csv(output_dir / f"{name_part}_pool_noncoding.csv", index=False)

        # 4. Individual biotypes
        for biotype, group_df in df.groupby('Biotype'):
            safe_biotype = str(biotype).replace('/', '_').replace(' ', '_')
            group_df.to_csv(output_dir / f"{name_part}_split_biotype_{safe_biotype}.tsv", sep='\t', index=False)

    print(f"\n[Success] Annotated {len(files_to_process)} files. Results saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Annotate transcripts with Ensembl gene IDs and biotypes.")
    parser.add_argument("--annotation", type=Path, default=DATA_DIR / "annotation" / "Gene2Transcript2Biotype_mapping.txt")
    parser.add_argument("--input-dir", type=Path, default=RESULTS_DIR / "01_combined")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "02_biotypes")
    args = parser.parse_args()
    main(args.annotation, args.input_dir, args.output_dir)
