# Figures: Supplementary Fig. 1h-i
# Summarize reference-based annotation concordance.

import numpy as np
import pandas as pd
import scanpy as sc

h5ad_path = "data/deconvolution/HGSOC/decov_adata.h5ad"
csv_path = "data/deconvolution/HGSOC/cell_proportion_all_samples.csv"
out_path = "data/deconvolution/HGSOC/decov_adata_with_sec_subtype.h5ad"

adata = sc.read_h5ad(h5ad_path)
prop = pd.read_csv(csv_path)

meta_cols = {"sample", "cell_id", "assigned_type", "max_proportion"}
prob_cols = [c for c in prop.columns if c not in meta_cols]

if len(prob_cols) < 2:
    raise ValueError("At least two probability columns are required to identify the second-ranked cell type.")

prop[prob_cols] = prop[prob_cols].apply(pd.to_numeric, errors="coerce")

prob_values = prop[prob_cols].to_numpy(dtype=float)
second_idx = np.argsort(prob_values, axis=1)[:, -2]

prop["sec_subtype"] = np.array(prob_cols)[second_idx]
prop["sec_proportion"] = prob_values[np.arange(prob_values.shape[0]), second_idx]

prop_key = prop["sample"].astype(str) + "||" + prop["cell_id"].astype(str)
adata_key = adata.obs["sample"].astype(str) + "||" + adata.obs_names.astype(str)

sec_subtype_map = pd.Series(prop["sec_subtype"].values, index=prop_key)
sec_proportion_map = pd.Series(prop["sec_proportion"].values, index=prop_key)

adata.obs["sec_subtype"] = adata_key.map(sec_subtype_map).astype("category")
adata.obs["sec_proportion"] = adata_key.map(sec_proportion_map)

missing = adata.obs["sec_subtype"].isna().sum()
print(f"Cells without sec_subtype: {missing}")

obs = adata.obs

obs["sec_subtype"] = obs["sec_subtype"].astype("str")
obs.loc[
    obs["sec_proportion"] < 0.1,
    "sec_subtype"
] = "Others"

obs["annotations"] = obs["annotations"].replace({"Malignant/Epithelial": "Epithelial"})


obs["first_maintype"] = obs["first_subtype"].replace({
    "Other stromal cells": "Fibroblast",
    "Monocyte": "Macrophage",
    "Mesothelial cells": "Fibroblast",
    "Epithelial cells": "Epithelial",
    "Endothelial cells": "Endothelial",
    "CD4+ T": "T",
    "CD8+ T": "T",
})

obs["sec_maintype"] = obs["sec_subtype"].replace({
    "Other stromal cells": "Fibroblast",
    "Monocyte": "Macrophage",
    "Mesothelial cells": "Fibroblast",
    "Epithelial cells": "Epithelial",
    "Endothelial cells": "Endothelial",
    "CD4+ T": "T",
    "CD8+ T": "T",
})

obs["annotations"] = obs["annotations"].astype("str")
obs["first_maintype"] = obs["first_maintype"].astype("str")
obs["sec_maintype"] = obs["sec_maintype"].astype("str")

mask = (
    (obs["annotations"] == obs["first_maintype"]) |
    (obs["annotations"] == obs["sec_maintype"])
)

n_match = mask.sum()
n_total = len(obs)
percentage = n_match / n_total * 100

print(f"Matched cells: {n_match}")
print(f"Total cells: {n_total}")
print(f"Proportion: {percentage:.2f}%")


obs["match"] = mask
result = (
    obs.groupby("sample")
       .agg(
           matched_cells=("match", "sum"),
           total_cells=("match", "size")
       )
)

result["matched_percentage"] = (
    result["matched_cells"] / result["total_cells"] * 100
)

result.to_csv(
    "sample_match_statistics.csv",
    float_format="%.2f"
)


filtered_obs = obs[obs["n_genes"]>=50]

mask = (
    (filtered_obs["annotations"] == filtered_obs["first_maintype"]) |
    (filtered_obs["annotations"] == filtered_obs["sec_maintype"])
)

n_match = mask.sum()
n_total = len(filtered_obs)
percentage = n_match / n_total * 100

print(f"Matched cells: {n_match}")
print(f"Total cells: {n_total}")
print(f"Proportion: {percentage:.2f}%")


obs = pd.read_csv("data/deconvolution/HGSOC/decov_adata_obs.csv", index_col=0)

lowumi_cells = pd.read_csv("data/h5ad/100samples_lowUMI_cell_ids.csv")["cell_id"].astype(str)
obs.index = obs.index.astype(str)

obs_filtered = obs[
    ~obs.index.isin(lowumi_cells)
].copy()

mask = (
    (obs_filtered["annotations"] == obs_filtered["first_maintype"]) |
    (obs_filtered["annotations"] == obs_filtered["sec_maintype"])
)

n_match = mask.sum()
n_total = len(obs_filtered)
percentage = n_match / n_total * 100

print(f"Matched cells: {n_match}")
print(f"Total cells: {n_total}")
print(f"Proportion: {percentage:.2f}%")


