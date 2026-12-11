import argparse
import glob
import math
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

# Publication-ready MDPI figure styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.titlesize": 11,
        "pdf.fonttype": 42,
    }
)


def save_mdpi_fig(fig, output_dir: Path, base_name: str):
    tiff_path = output_dir / f"{base_name}.tiff"
    pdf_path = output_dir / f"{base_name}.pdf"

    try:
        fig.savefig(tiff_path, dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    except Exception:
        fig.savefig(tiff_path, dpi=600, bbox_inches="tight")

    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"  [+] Saved figure: {base_name} (.tiff and .pdf)")


def main(input_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    file_paths = sorted(glob.glob(str(input_dir / "*.csv")))

    if not file_paths:
        print(f"[Error] No .csv files found in {input_dir}")
        return

    print(f"[*] Found {len(file_paths)} files for outlier filtering.")

    for f_idx, file_path in enumerate(file_paths, start=1):
        file_name_clean = os.path.splitext(os.path.basename(file_path))[0]
        print(f"\n{'='*70}\nPROCESSING ({f_idx}/{len(file_paths)}): {file_name_clean}\n{'='*70}")

        try:
            df = pd.read_csv(file_path, sep=",", index_col=0)
            lfc_columns = [col for col in df.columns if "lfc" in col.lower()]
            num_cols = len(lfc_columns)

            if num_cols == 0:
                print("  [Skip] No LFC columns found.")
                continue

            n_cols = math.ceil(math.sqrt(num_cols))
            n_rows = math.ceil(num_cols / n_cols)
            fig_width = min(7.0, n_cols * 3.5)
            fig_height = n_rows * 3.0

            # Extreme Tukey fence (Q1 - 10*IQR, Q3 + 10*IQR)
            all_outlier_genes = set()
            outlier_stats = {}

            for col in lfc_columns:
                values = df[col].dropna()
                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 10.0 * iqr
                upper_bound = q3 + 10.0 * iqr
                outlier_stats[col] = {"lower": lower_bound, "upper": upper_bound}

                outliers_in_col = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index
                all_outlier_genes.update(outliers_in_col)

            all_outlier_genes = list(all_outlier_genes)
            df_outliers = df.loc[all_outlier_genes]
            df_cleaned = df.drop(index=all_outlier_genes)

            df_cleaned.to_csv(output_dir / f"{file_name_clean}_noout.csv")
            df_outliers.to_csv(output_dir / f"{file_name_clean}_out.csv")
            print(f"  [+] Tables saved. Initial: {len(df)} | Outliers removed: {len(df_outliers)} | Retained: {len(df_cleaned)}")

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
            axes = np.array(axes).flatten()

            for idx, col in enumerate(lfc_columns):
                ax = axes[idx]
                plot_data = df[col].dropna()
                ax.hist(plot_data, bins=40, color="#fb9a99", edgecolor="black", linewidth=0.5, alpha=0.8)
                ax.axvline(outlier_stats[col]["lower"], color="#e31a1c", linestyle="--", linewidth=1.0)
                ax.axvline(outlier_stats[col]["upper"], color="#e31a1c", linestyle="--", linewidth=1.0)
                ax.set_title(col)
                ax.set_xlabel("log2 Fold Change")
                ax.set_ylabel("Frequency")
                ax.grid(True, which="both", linestyle=":", alpha=0.5, linewidth=0.5)

            for j in range(num_cols, len(axes)):
                fig.delaxes(axes[j])

            fig.suptitle(f"LFC Distribution & Outlier Thresholds ({file_name_clean})", y=0.98)
            plt.tight_layout()
            save_mdpi_fig(fig, output_dir, f"{file_name_clean}_lfc_linear")
            plt.close(fig)

        except Exception as e:
            print(f"  [Error] Failed to process {file_name_clean}: {e}")

    print(f"\n[Success] Outlier filtering completed. Results saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter extreme LFC outliers (10 * IQR).")
    parser.add_argument("--input-dir", type=Path, default=RESULTS_DIR / "01_combined", help="Input CSV directory")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "03_outliers", help="Output directory")
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)
