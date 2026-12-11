# Figures: Fig. 3f,n; Extended Data Fig. 5i-j
# Score myCAF and iCAF signatures per spatial sample.

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc


PROJECT_ROOT = Path(
    "."
).resolve()

H5AD_PATH = PROJECT_ROOT / "data/h5ad/100samples_before_clustering.h5ad"
SAMPLE_COLUMN = "sample"
OUTPUT_CSV = PROJECT_ROOT / "data/hgsoc/fibro_obs_wt_score.csv"
TARGET_SUM = 1e4
RANDOM_STATE = 0
MIN_SIGNATURE_COVERAGE = 0.5


adata = sc.read_h5ad(H5AD_PATH)
if SAMPLE_COLUMN not in adata.obs.columns:
    raise KeyError(f"adata.obs lacks {SAMPLE_COLUMN!r}")
if not adata.obs_names.is_unique:
    duplicated = adata.obs_names[adata.obs_names.duplicated()][:10].tolist()
    raise ValueError(f"Duplicated 8-um bin IDs: {duplicated}")

upper_var_names = pd.Index(adata.var_names.astype(str).str.strip().str.upper())
if upper_var_names.has_duplicates:
    duplicated = upper_var_names[upper_var_names.duplicated()].unique()[:10].tolist()
    raise ValueError(f"Duplicated gene names after upper-case conversion: {duplicated}")


gene_lookup = dict(zip(upper_var_names, adata.var_names.astype(str)))

sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
sc.pp.log1p(adata)

obs = pd.read_csv("data/h5ad/100samples_integrated_obs.csv", index_col=0)
fibro_obs = obs[obs["annotations"]=="Fibroblast"]
fibro_adata = adata[adata.obs['annotations']=="Fibroblast"]

common_cells = fibro_adata.obs_names[fibro_adata.obs_names.isin(fibro_obs.index)]
fibro_adata = fibro_adata[common_cells]
fibro_obs = fibro_obs.loc[common_cells]
fibro_adata.obs = fibro_obs

fibro_adata = fibro_adata[fibro_adata.obs["nUMI"]>=20]


geneset = pd.read_csv("data/geneset/CAF_subtype-2025,cancercell,Liu.csv")
program_signatures = {
    row['subtype']: [gene.strip() for gene in row['geneset'].split(', ')]
    for _, row in geneset.iterrows()
}

def score_cells_within_sample(adata, signature_name, genes):
    'Calculate one signature score independently within every sample.'
    adata.obs[signature_name] = np.nan
    sample_values = adata.obs[SAMPLE_COLUMN].astype(str)
    for sample_id in sample_values.drop_duplicates():
        sample_mask = sample_values.eq(sample_id)
        adata_sample = adata[sample_mask].copy()
        sc.tl.score_genes(adata_sample, gene_list=genes, score_name=signature_name, random_state=RANDOM_STATE)
        adata.obs.loc[sample_mask, signature_name] = (
            adata_sample.obs[signature_name].to_numpy()
        )


program_names = list(program_signatures)
for number, (program_name, signature_genes) in enumerate(
    program_signatures.items(), start=1
):
    present_genes = [
        gene_lookup[gene] for gene in signature_genes if gene in gene_lookup
    ]
    coverage = len(present_genes) / len(signature_genes)
    print(
        f"[{number}/{len(program_signatures)}] {program_name}: "
        f"{len(present_genes)}/{len(signature_genes)} genes"
    )
    score_cells_within_sample(
        fibro_adata,
        signature_name=program_name,
        genes=present_genes,
    )


# %% 5. Save one bin-by-program CSV table
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
score_table = fibro_adata.obs[[SAMPLE_COLUMN, *program_names]].copy()
score_table.index = score_table.index.astype(str)
score_table.index.name = "cell_id"
score_table.to_csv(OUTPUT_CSV, float_format="%.3f")

print(
    f"Saved {score_table.shape[0]:,} 8-um bins and "
    f"{len(program_names)} consensus MP scores to:\n{OUTPUT_CSV}"
)
