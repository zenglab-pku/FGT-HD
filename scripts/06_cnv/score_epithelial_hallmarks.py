# Figures: Fig. 4h; Extended Data Fig. 7a
# Score hallmark pathways for integrated spatial analyses.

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
OUTPUT_CSV = PROJECT_ROOT / "data/CNV/epithelial_hallmark_scores.csv"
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
epi_obs = obs[obs["subtype"]=="Epithelial"]


common_cells = adata.obs_names[adata.obs_names.isin(epi_obs.index)]
epi_adata = adata[common_cells]
epi_obs = epi_obs.loc[common_cells]
epi_adata.obs = epi_obs

epi_adata = epi_adata[epi_adata.obs["nUMI"]>=20]


def read_gmt_file(gmt_path):
    gene_sets = {}
    with open(gmt_path, 'r') as file:
        for line in file:
            split_line = line.strip().split('\t')
            pathway_name = split_line[0]
            genes = split_line[2:]
            gene_sets[pathway_name] = genes
    return gene_sets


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


program_signatures = read_gmt_file("data/geneset/h.all.v2023.2.Hs.symbols.gmt")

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
        epi_adata,
        signature_name=program_name,
        genes=present_genes,
    )


# %% 5. Save one bin-by-program CSV table
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
score_table = epi_adata.obs[[SAMPLE_COLUMN, *program_names]].copy()
score_table.index = score_table.index.astype(str)
score_table.index.name = "cell_id"
score_table.to_csv(OUTPUT_CSV, float_format="%.3f")

print(
    f"Saved {score_table.shape[0]:,} 8-um bins and "
    f"{len(program_names)} consensus MP scores to:\n{OUTPUT_CSV}"
)


"""
score_obs[['sample','HALLMARK_INFLAMMATORY_RESPONSE', 'HALLMARK_INTERFERON_ALPHA_RESPONSE','HALLMARK_INTERFERON_GAMMA_RESPONSE','HALLMARK_TNFA_SIGNALING_VIA_NFKB']]
score_obs[['sample','HALLMARK_E2F_TARGETS','HALLMARK_G2M_CHECKPOINT','HALLMARK_INFLAMMATORY_RESPONSE','HALLMARK_INTERFERON_ALPHA_RESPONSE','HALLMARK_INTERFERON_GAMMA_RESPONSE','HALLMARK_MYC_TARGETS_V1','HALLMARK_MYC_TARGETS_V2','HALLMARK_PI3K_AKT_MTOR_SIGNALING']]

"""
