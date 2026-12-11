# Figures: Figs. 2-4
# Combine per-sample consensus program score tables.

import os
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(
    "."
)
SCORE_ROOT = (
    PROJECT_ROOT
    / "data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/"
    "cross_cluster_program_scores_h5ad"
)
SCORE_DIR = SCORE_ROOT / "scores"
PROGRAM_GENES_CSV = (
    PROJECT_ROOT
    / "data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/"
    "cross_cluster_program_top50_genes_long.csv"
)
OUTPUT_CSV = SCORE_ROOT / "all_samples_consensus_program_scores.csv"


program_table = pd.read_csv(PROGRAM_GENES_CSV)
program_names = list(dict.fromkeys(program_table["program_class"].dropna()))
if len(program_names) != 7:
    raise ValueError(f"Expected 7 programs, found {len(program_names)}")


score_files = sorted(SCORE_DIR.glob("*.parquet"))
if not score_files:
    raise FileNotFoundError(f"No Parquet score files found in {SCORE_DIR}")

frames = []
for number, score_file in enumerate(score_files, start=1):
    print(f"[{number}/{len(score_files)}] Reading {score_file.name}")
    frame = pd.read_parquet(
        score_file,
        columns=["sample", "barcode", *program_names],
    )
    frame["cell_id"] = frame["barcode"].astype(str).str.strip()
    frame = frame.set_index("cell_id")[["sample", *program_names]]
    frames.append(frame)

all_scores = pd.concat(frames, axis=0)
if not all_scores.index.is_unique:
    duplicated = all_scores.index[all_scores.index.duplicated()].unique()[:10].tolist()
    raise ValueError(f"Duplicated cell IDs after combining samples: {duplicated}")

all_scores.to_csv(
    OUTPUT_CSV,
    index=True,
    index_label="cell_id",
    float_format="%.6g",
)
print(f"Saved {all_scores.shape[0]:,} cells and {len(program_names)} scores to:")
print(OUTPUT_CSV)

# Write the table consumed by the final tumor-zone and CNV figure notebooks.
figure_input = Path("data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/100samples_obs_wt_consensus_score.csv")
figure_input.parent.mkdir(parents=True, exist_ok=True)
all_scores.to_csv(figure_input, index_label="cell_id", float_format="%.6g")
