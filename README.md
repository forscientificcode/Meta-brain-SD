# Transcriptomic Architecture of Acute Sleep Deprivation in the Mouse Brain

Reproducible Python (v3.10) pipeline for differential expression integration, biotype stratification, outlier filtering, hybrid K-Means++/Fuzzy C-Means clustering, Gene Ontology over-representation analysis (ORA), and human HGNC ortholog mapping.

## Repository Structure
```text
├── data/
│   ├── raw_deseq/          # DESeq2 result tables (*_SD_<hours>_vs_0_res.txt)
│   ├── annotation/         # Ensembl release 115 GRCm39 mapping tables
│   └── external/           # Mouse GO GMT (Oct 2026) & BioMart mouse-human orthologs
├── scripts/
│   ├── 01_combine_deseq2.py
│   ├── 02_annotate_biotypes.py
│   ├── 03_filter_outliers.py
│   ├── 04_fuzzy_clustering.py
│   ├── 05_plot_clusters.py
│   ├── 06_go_enrichment.py
│   └── 07_map_human_orthologs.py
└── results/                # Generated tables and publication figures (600 DPI TIFF + PDF)
```

## Installation
```bash
conda create -n sd_transcriptome python=3.10 -y
conda activate sd_transcriptome
pip install -r requirements.txt
```

## Pipeline Execution (Neocortex Example: |LFC| >= 1.0, Padj < 0.05)

### Step 1: Integrate DESeq2 time-point contrasts
```bash
python scripts/01_combine_deseq2.py \
  --input-dir data/raw_deseq \
  --output-dir results/01_combined
```

### Step 2: Biotype annotation & coding / non-coding stratification
```bash
python scripts/02_annotate_biotypes.py \
  --annotation data/annotation/Gene2Transcript2Biotype_mapping.txt \
  --input-dir results/01_combined \
  --output-dir results/02_biotypes
```

### Step 3: Extreme outlier filtering (Tukey fence: Q1 - 10*IQR, Q3 + 10*IQR)
```bash
python scripts/03_filter_outliers.py \
  --input-dir results/02_biotypes \
  --output-dir results/03_outliers
```

### Step 4: Hybrid K-Means++ / Fuzzy C-Means clustering (m = 1.5, 20 restarts, K = 2..15)
Run separately for protein-coding mRNAs and lncRNAs:
```bash
# Protein-coding mRNAs (K = 8)
python scripts/04_fuzzy_clustering.py \
  --input results/03_outliers/combined_deseq_padj_0.05_LFC_1.0_pool_coding_noout.csv \
  --output-dir results/04_clustering_coding \
  --max-k 15

# Long non-coding RNAs (K = 8)
python scripts/04_fuzzy_clustering.py \
  --input results/03_outliers/combined_deseq_padj_0.05_LFC_1.0_pool_noncoding_noout.csv \
  --output-dir results/04_clustering_noncoding \
  --max-k 15
```

### Step 5: Publication-grade cluster profile and UMAP figures
```bash
python scripts/05_plot_clusters.py \
  --input-dir results/04_clustering_coding \
  --output-dir results/05_plots_coding

python scripts/05_plot_clusters.py \
  --input-dir results/04_clustering_noncoding \
  --output-dir results/05_plots_noncoding
```

### Step 6: Gene Ontology Over-Representation Analysis & Jaccard Enrichment Maps
```bash
python scripts/06_go_enrichment.py \
  --clustering-dir results/04_clustering_coding \
  --background-deseq results/01_combined/combined_deseq_ALL.csv \
  --annotation data/annotation/ensembl_mouse_mapping.csv \
  --gmt data/external/Mouse_GO_current.gmt \
  --output-dir results/06_go_enrichment_coding
```

### Step 7: Mouse-to-human HGNC ortholog mapping
```bash
python scripts/07_map_human_orthologs.py \
  --orthologs data/external/mouse_human_orthologs.txt \
  --background-deseq results/01_combined/combined_deseq_ALL.csv \
  --clustering-dir results/04_clustering_coding \
  --output-dir results/07_human_orthologs_coding
```
