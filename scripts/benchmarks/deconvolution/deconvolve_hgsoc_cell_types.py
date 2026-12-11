# Figures: Supplementary Fig. 1h-i
# Benchmark major-lineage annotations against a HGSOC reference.

import spotiphy
import numpy as np
import pandas as pd
import scanpy as sc
import squidpy as sq
import anndata as ad
import gc
import os

import torch


batch_size = 100000
device = 'cuda' if torch.cuda.is_available() else 'cpu'

adata_sc = sc.read_h5ad("data/sc_ref/OC/raw_adata.h5ad")
adata_sc.layers["counts"] = adata_sc.X.copy()
adata_st_all = sc.read_h5ad("data/h5ad/HGSOC_before_clustering.h5ad")
adata_st_all.layers["counts"] = adata_st_all.X.copy()

key_type = "maintypes_2"
type_list = sorted(list(adata_sc.obs[key_type].unique().astype(str)))
results_folder = f'data/deconvolution/HGSOC/'
if not os.path.exists(results_folder):
    os.makedirs(results_folder)

sample_list = adata_st_all.obs["sample"].unique().tolist()
adata_st_list = []
cell_proportion_all_list = []
marker_gene_list = pd.read_csv("data/deconvolution/HGSOC/marker_gene.csv",index_col=0)
marker_gene = marker_gene_list["gene"].tolist()

for sample in sample_list:
    print(sample)
    adata_st = adata_st_all[adata_st_all.obs["sample"]==sample].copy()

    adata_st = adata_st[:, ~adata_st.var_names.duplicated()].copy()
    sc.pp.filter_cells(adata_st, min_genes=1)
    sc.pp.filter_genes(adata_st, min_cells=1)

    adata_st.obsm['spatial'] = adata_st.obsm['spatial'].astype(float)
    adata_st_raw = adata_st.copy()
    adata_sc_norm, adata_st_norm = spotiphy.initialization(adata_sc, adata_st, verbose=1)

    shared_marker_genes = [
        gene for gene in marker_gene
        if gene in adata_sc_norm.var_names and gene in adata_st_norm.var_names
    ]

    adata_sc_norm_marker = adata_sc_norm[:, shared_marker_genes]
    adata_st_norm_marker = adata_st_norm[:, shared_marker_genes]
    sc_ref = spotiphy.construct_sc_ref(adata_sc_norm_marker, key_type=key_type)


    total_cells = adata_st_norm_marker.n_obs
    cell_proportion_list = []

    for i in range(0, total_cells, batch_size):
        print(f"Processing batch {i//batch_size + 1}: cells {i} to {min(i + batch_size, total_cells)}")
        adata_batch = adata_st_norm_marker[i : min(i + batch_size, total_cells)].copy()
        X_batch = np.array(adata_batch.X)
        batch_proportion = spotiphy.deconvolution.estimation_proportion(
            X_batch, adata_sc_norm_marker, sc_ref, type_list, key_type,
            n_epoch=4000, plot=False, batch_prior=1, device=device
        )

        cell_proportion_list.append(batch_proportion)

    cell_proportion = np.concatenate(cell_proportion_list, axis=0)
    cell_proportion = pd.DataFrame(cell_proportion, columns=type_list)
    cell_proportion.columns = type_list
    if len(cell_proportion) != adata_st_raw.n_obs:
        raise ValueError(
            f"{sample}: cell_proportion rows ({len(cell_proportion)}) "
            f"do not match adata_st_raw cells ({adata_st_raw.n_obs})."
        )

    row_max = cell_proportion.max(axis=1)
    cell_type_assignment = cell_proportion.idxmax(axis=1)
    cell_type_assignment[row_max < 0.3] = "Others"
    adata_st_raw.obs["cell_subtype"] = cell_type_assignment.tolist()

    cell_proportion_out = cell_proportion.copy()
    cell_proportion_out.insert(0, "max_proportion", row_max.tolist())
    cell_proportion_out.insert(0, "assigned_type", cell_type_assignment.tolist())
    cell_proportion_out.insert(0, "cell_id", adata_st_raw.obs_names.astype(str).tolist())
    cell_proportion_out.insert(0, "sample", sample)
    cell_proportion_all_list.append(cell_proportion_out)

    adata_st_list.append(adata_st_raw)

    del adata_sc_norm
    del adata_st_norm
    del adata_st_raw
    gc.collect()


ad_st_full = ad.concat(adata_st_list, axis=0, join='outer', fill_value=0)
cell_proportion_all = pd.concat(cell_proportion_all_list, axis=0, ignore_index=True)
cell_proportion_all.to_csv(os.path.join(results_folder, "cell_proportion_all_samples.csv"), index=False)
ad_st_full.write_h5ad("data/deconvolution/HGSOC/decov_adata.h5ad")

