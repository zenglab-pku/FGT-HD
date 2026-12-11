# Figures: Fig. 3a-f; Fig. 4h-i; Fig. 5c
# Calculate tissue-aware signed distances to the tumor-core edge.

# %% Imports
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import ndimage as ndi
from tqdm.auto import tqdm


# %% Settings
INPUT_FILE = "data/h5ad/100samples_integrated_obs.csv"
OUTPUT_DIR = "data/neighbor/tumor_boundary"

MIN_NUMI = 20
CN_COL = "CN_10"
SUBTYPE_COL = "subtype"

TUMOR_CORE_LABELS = {"CN6"}


MIN_TUMOR_ISLAND_BINS = 50
BIN_UM = 8.0

REGION_ORDER = ["Tumor interior", "Tumor edge", "Stroma edge", "Stroma"]
REGION_PALETTE = {
    "Tumor interior": "#7F3C8D",
    "Tumor edge": "#E31A1C",
    "Stroma edge": "#33A02C",
    "Stroma": "#D3D3D3",
}


# %% Function: boundary + signed distance on one sample's array grid
def compute_sample_boundary(
    sample_obs,
    tumor_core_labels,
    min_tumor_island_bins=1,
    cn_col=CN_COL,
    bin_um=BIN_UM,
):
    'Return per-bin region labels and signed distance, aligned to ``sample_obs``.'
    coords = sample_obs[["array_row", "array_col"]].to_numpy(dtype=int)
    r_min, c_min = coords.min(axis=0)
    r_max, c_max = coords.max(axis=0)
    shape = (r_max - r_min + 1, c_max - c_min + 1)

    rr = coords[:, 0] - r_min
    cc = coords[:, 1] - c_min

    tissue = np.zeros(shape, dtype=bool)
    tumor = np.zeros(shape, dtype=bool)
    tissue[rr, cc] = True
    tumor[rr, cc] = sample_obs[cn_col].isin(tumor_core_labels).to_numpy()


    if min_tumor_island_bins > 1:
        labels, n_islands = ndi.label(tumor, structure=ndi.generate_binary_structure(2, 2))
        if n_islands > 0:
            island_sizes = ndi.sum(tumor, labels, index=np.arange(1, n_islands + 1))
            kept = np.arange(1, n_islands + 1)[island_sizes >= min_tumor_island_bins]
            tumor = np.isin(labels, kept)


    tumor_neigh = ndi.convolve(tumor.astype(np.uint8), np.ones((3, 3)), mode="constant", cval=0)
    tissue_neigh = ndi.convolve(tissue.astype(np.uint8), np.ones((3, 3)), mode="constant", cval=0)
    non_tumor_tissue_neigh = tissue_neigh - tumor_neigh

    tumor_edge = tumor & (non_tumor_tissue_neigh >= 1)
    stroma_edge = tissue & (~tumor) & (tumor_neigh >= 1)


    dist_to_edge = (ndi.distance_transform_edt(~tumor_edge) if tumor_edge.any()
                    else np.full(shape, np.nan))
    signed_dist = np.where(tumor, -dist_to_edge, dist_to_edge)

    region = np.full(shape, "", dtype=object)
    region[tumor & ~tumor_edge] = "Tumor interior"
    region[tumor_edge] = "Tumor edge"
    region[stroma_edge] = "Stroma edge"
    region[tissue & ~tumor & ~stroma_edge] = "Stroma"

    return {
        "region": region[rr, cc].astype(str),
        "signed_dist_bins": signed_dist[rr, cc],
        "signed_dist_um": signed_dist[rr, cc] * bin_um,
        "n_tumor": int(tumor.sum()),
        "n_tumor_edge": int(tumor_edge.sum()),
        "n_stroma_edge": int(stroma_edge.sum()),
        "n_stroma": int(tissue.sum() - tumor.sum() - stroma_edge.sum()),
    }


# %% Read obs and apply the same nUMI filter as the neighbour-proportion scripts
obs = pd.read_csv(INPUT_FILE, index_col=0)

required_columns = {"sample", "array_row", "array_col", "nUMI", CN_COL}
missing_columns = required_columns.difference(obs.columns)
if missing_columns:
    raise ValueError(f"Input is missing required columns: {sorted(missing_columns)}")

obs = obs.loc[obs["nUMI"].ge(MIN_NUMI)].copy()
if obs.empty:
    raise ValueError(f"No cells remain after filtering nUMI >= {MIN_NUMI}.")

if SUBTYPE_COL not in obs.columns:
    print(f"Note: '{SUBTYPE_COL}' column absent; downstream per-subtype summaries will skip it.")

print(f"Retained {len(obs):,} cells with nUMI >= {MIN_NUMI}.")


# %% Compute boundary + signed distance for every sample
output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

all_records = []
region_counts = {}
for sample, sample_obs in tqdm(obs.groupby("sample", sort=False), desc="Samples"):
    result = compute_sample_boundary(
        sample_obs,
        tumor_core_labels=TUMOR_CORE_LABELS,
        min_tumor_island_bins=MIN_TUMOR_ISLAND_BINS,
        cn_col=CN_COL,
        bin_um=BIN_UM,
    )

    record = pd.DataFrame(
        {
            "sample": sample,
            "array_row": sample_obs["array_row"].to_numpy(),
            "array_col": sample_obs["array_col"].to_numpy(),
            SUBTYPE_COL: (
                sample_obs[SUBTYPE_COL].to_numpy() if SUBTYPE_COL in sample_obs.columns else None
            ),
            CN_COL: sample_obs[CN_COL].to_numpy(),
            "region": result["region"],
            "signed_dist_bins": result["signed_dist_bins"],
            "signed_dist_um": result["signed_dist_um"],
        },
        index=sample_obs.index,
    )
    record.index.name = "cell_id"
    all_records.append(record)

    region_counts[sample] = {
        "Tumor interior": result["n_tumor"] - result["n_tumor_edge"],
        "Tumor edge": result["n_tumor_edge"],
        "Stroma edge": result["n_stroma_edge"],
        "Stroma": result["n_stroma"],
    }

result_all = pd.concat(all_records)
result_all.to_csv(output_dir / "tumor_boundary_signed_distance_all_samples.csv", float_format="%.3f")

region_counts = (
    pd.DataFrame(region_counts).T.reindex(columns=REGION_ORDER).fillna(0).astype(int)
)
region_counts.index.name = "sample"
region_counts.to_csv(output_dir / "tumor_boundary_region_counts.csv")

if SUBTYPE_COL in result_all.columns:
    median_dist = (
        result_all.groupby(["sample", SUBTYPE_COL])["signed_dist_um"]
        .median()
        .reset_index()
        .rename(columns={"signed_dist_um": "median_signed_dist_um"})
    )
    median_dist.to_csv(
        output_dir / "median_signed_dist_by_sample_subtype.csv", float_format="%.2f"
    )

print(
    f"Saved per-bin results, per-sample region counts and median signed distances to: "
    f"{output_dir}"
)

