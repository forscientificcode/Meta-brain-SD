import argparse
import re
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"


def process_deseq_directory(target_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    file_suffix = "_vs_0_res.txt"
    file_paths = list(target_dir.glob(f"*{file_suffix}"))

    if not file_paths:
        print(f"[Error] No files with suffix '{file_suffix}' found in {target_dir}")
        return

    print(f"[*] Found {len(file_paths)} DESeq2 result files to process.")
    data_dict = {}

    for path in file_paths:
        match = re.search(r'_SD_(\d+)', path.name)
        if not match:
            print(f"[Warning] Could not extract time point from {path.name}, skipping.")
            continue

        hours_str = match.group(1)
        hours_int = int(hours_str)
        time_label = f"{hours_str}h"

        df = pd.read_csv(path, sep='\t')

        first_col = str(df.columns[0])
        if first_col.startswith('Unnamed:') or first_col == '':
            df = df.rename(columns={df.columns[0]: 'Transcript'})
        else:
            df = df.reset_index().rename(columns={'index': 'Transcript'})

        if 'log2FoldChange' not in df.columns or 'padj' not in df.columns:
            print(f"[Error] Missing 'log2FoldChange' or 'padj' columns in {path.name}.")
            continue

        df['Transcript'] = (
            df['Transcript'].astype(str).str.strip()
            .str.replace('transcript:', '', regex=False)
            .str.split('.').str[0]
        )
        df = df.drop_duplicates(subset=['Transcript'])

        df_subset = df[['Transcript', 'log2FoldChange', 'padj']].copy()
        data_dict[(hours_int, time_label)] = df_subset

    if not data_dict:
        print("[Error] No valid time-point datasets loaded. Exiting.")
        return

    sorted_points = sorted(data_dict.keys(), key=lambda x: x[0])
    combined_df = None

    for _, time_label in sorted_points:
        df_point = data_dict[(_, time_label)][['Transcript', 'log2FoldChange']].copy()
        df_point.columns = ['Transcript', f'LFC_{time_label}']
        combined_df = df_point if combined_df is None else pd.merge(combined_df, df_point, on='Transcript', how='outer')

    for _, time_label in sorted_points:
        df_point = data_dict[(_, time_label)][['Transcript', 'padj']].copy()
        df_point.columns = ['Transcript', f'Padj_{time_label}']
        combined_df = pd.merge(combined_df, df_point, on='Transcript', how='outer')

    lfc_cols = [c for c in combined_df.columns if c.startswith('LFC_')]
    padj_cols = [c for c in combined_df.columns if c.startswith('Padj_')]

    def apply_filters(df, max_padj=0.05, min_lfc=None):
        mask = pd.Series(False, index=df.index)
        for lfc_c, padj_c in zip(lfc_cols, padj_cols):
            cond = df[padj_c] < max_padj
            if min_lfc is not None:
                # Non-strict inequality matching Materials and Methods (|LFC| >= threshold)
                cond = cond & (df[lfc_c].abs() >= min_lfc)
            mask = mask | cond
        return df[mask]

    full_output = output_dir / "combined_deseq_ALL.csv"
    combined_df.to_csv(full_output, index=False)
    print(f"[+] Saved full table: {full_output.name} (rows: {len(combined_df)})")

    f1_df = apply_filters(combined_df, max_padj=0.05)
    f1_output = output_dir / "combined_deseq_padj_0.05.csv"
    f1_df.to_csv(f1_output, index=False)
    print(f"[+] Saved filtered table (padj < 0.05): {f1_output.name} (rows: {len(f1_df)})")

    f2_df = apply_filters(combined_df, max_padj=0.05, min_lfc=0.58)
    f2_output = output_dir / "combined_deseq_padj_0.05_LFC_0.58.csv"
    f2_df.to_csv(f2_output, index=False)
    print(f"[+] Saved filtered table (padj < 0.05, |LFC| >= 0.58): {f2_output.name} (rows: {len(f2_df)})")

    f3_df = apply_filters(combined_df, max_padj=0.05, min_lfc=1.0)
    f3_output = output_dir / "combined_deseq_padj_0.05_LFC_1.0.csv"
    f3_df.to_csv(f3_output, index=False)
    print(f"[+] Saved filtered table (padj < 0.05, |LFC| >= 1.0): {f3_output.name} (rows: {len(f3_df)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine DESeq2 results across SD time points.")
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR / "raw_deseq", help="Directory with *_vs_0_res.txt files")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "01_combined", help="Output directory")
    args = parser.parse_args()
    process_deseq_directory(args.input_dir, args.output_dir)
