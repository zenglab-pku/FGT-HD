# Figures: Extended Data Fig. 2d
# Aggregate within-compartment subtype co-localization counts.

import gc
from pathlib import Path

import pandas as pd
import scanpy as sc
import squidpy as sq


ADATA_PATH = Path(
    "data/h5ad/"
    "100samples_before_clustering.h5ad"
)
OBS_PATH = Path(
    "data/h5ad/"
    "100samples_integrated_obs.csv"
)
OUTPUT_DIR = Path(
    "data/neighbor/enrichment/"
    "subtype_by_CN10"
)


SUBTYPE_ORDER = [
    "NK", "CD4", "CD8", "T", "B", "DC", "Mast", "Neutrophil", "Monocyte",
    "Macrophage", "Endothelial", "Pericyte", "SMC", "Fibroblast",
    "Epithelial", "Others",
]
CN10_ORDER = ["CN1", "CN2", "CN3", "CN4", "CN5", "CN6", "CN7", "CN8", "CN9", "CN10"]


adata = sc.read_h5ad(ADATA_PATH)
obs = pd.read_csv(OBS_PATH, index_col=0)
obs = obs.loc[obs["nUMI"] >= 20].copy()


for annotation in ("subtype", "CN_10"):
    obs[annotation] = obs[annotation].astype("string").str.strip()
    missing_string = obs[annotation].str.lower().isin({"", "nan", "none", "na", "n/a"})
    obs.loc[missing_string, annotation] = pd.NA

obs = obs.loc[obs["subtype"].notna() & obs["CN_10"].notna()].copy()


unknown_subtypes = obs.loc[~obs["subtype"].isin(SUBTYPE_ORDER), "subtype"].unique().tolist()
unknown_cn10 = obs.loc[~obs["CN_10"].isin(CN10_ORDER), "CN_10"].unique().tolist()
if unknown_subtypes or unknown_cn10:
    messages = []
    if unknown_subtypes:
        messages.append(f"subtype: {unknown_subtypes[:20]}")
    if unknown_cn10:
        messages.append(f"CN_10: {unknown_cn10[:20]}")
    raise ValueError(
        "Labels outside the predefined category order were found after "
        "cleaning; update SUBTYPE_ORDER/CN10_ORDER or correct the metadata. "
        + "; ".join(messages)
    )

filtered_adata = adata[obs.index].copy()
filtered_adata.obs = obs.copy()
del adata
gc.collect()


filtered_adata.obs["sample"] = pd.Categorical(filtered_adata.obs["sample"])
filtered_adata.obs["subtype"] = pd.Categorical(
    filtered_adata.obs["subtype"], categories=SUBTYPE_ORDER, ordered=True
)
filtered_adata.obs["CN_10"] = pd.Categorical(
    filtered_adata.obs["CN_10"], categories=CN10_ORDER, ordered=True
)

filtered_adata = filtered_adata[filtered_adata.obs["subtype"].notna() & filtered_adata.obs["CN_10"].notna()].copy()

sq.gr.spatial_neighbors(
    filtered_adata,
    n_rings=2,
    coord_type="grid",
    n_neighs=8,
    library_key="sample",
)


cn10_count_sums = {
    cn10: pd.DataFrame(0, index=SUBTYPE_ORDER, columns=SUBTYPE_ORDER, dtype="int64")
    for cn10 in CN10_ORDER
}


for sample in filtered_adata.obs["sample"].cat.categories:
    sample_adata = filtered_adata[filtered_adata.obs["sample"] == sample].copy()

    for cn10 in CN10_ORDER:
        group_adata = sample_adata[sample_adata.obs["CN_10"] == cn10].copy()
        if group_adata.n_obs == 0:
            continue

        group_adata.obs["subtype"] = group_adata.obs["subtype"].cat.remove_unused_categories()
        present_subtypes = group_adata.obs["subtype"].cat.categories.tolist()
        if len(present_subtypes) < 2:
            print(f"skip {sample}, {cn10}: <2 subtypes present")
            continue

        print(f"processing {sample}, {cn10}")
        sq.gr.nhood_enrichment(group_adata, cluster_key="subtype", n_perms=100)
        count_matrix = group_adata.uns["subtype_nhood_enrichment"]["count"]
        count_df = pd.DataFrame(
            count_matrix,
            index=present_subtypes,
            columns=present_subtypes,
            dtype="int64",
        )
        cn10_count_sums[cn10].loc[present_subtypes, present_subtypes] += count_df


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for cn10 in CN10_ORDER:
    output_path = OUTPUT_DIR / f"{cn10}_subtype_nhood_enrichment_count_sum.csv"
    cn10_count_sums[cn10].to_csv(output_path)
    print(f"wrote {output_path}")
