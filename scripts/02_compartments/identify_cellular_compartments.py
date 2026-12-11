# Figures: Fig. 2a-b
# Cluster neighborhood composition with PCA and K-means.

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# %% Settings
PROPORTION_DIR = Path(
    "data/neighbor/celltype_proportions"
)
OUTPUT_DIR = PROPORTION_DIR / "CN"

SELECTED_RING = 2
K_VALUES = range(2, 21)


SELECTED_K = 10

RANDOM_STATE = 42
MAX_PCS = 15

MAX_CELLS_FOR_SILHOUETTE = 10_000


CN_MERGE_MAP = {}


# %% Read the selected ring proportion table and filter zero-neighbour cells
INPUT_FILE = PROPORTION_DIR / f"subtype_neighbor_proportions_square_ring_{SELECTED_RING}.csv"
if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Neighbour-proportion file not found: {INPUT_FILE}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
neighbour_proportions = pd.read_csv(INPUT_FILE, index_col=0)
neighbour_proportions.index = neighbour_proportions.index.astype(str)
neighbour_proportions.index.name = "cell_id"

if neighbour_proportions.index.has_duplicates:
    raise ValueError("The selected proportion table contains duplicate cell IDs.")
try:
    neighbour_proportions = neighbour_proportions.astype(np.float32)
except ValueError as error:
    raise ValueError("All neighbour-proportion columns must be numeric.") from error

valid_neighbourhoods = neighbour_proportions.sum(axis=1) > 0
if valid_neighbourhoods.sum() < 2:
    raise ValueError("Fewer than two cells have non-zero neighbour proportions.")

neighbour_proportions = neighbour_proportions.loc[valid_neighbourhoods].copy()
if not np.allclose(neighbour_proportions.sum(axis=1).to_numpy(), 1.0, atol=1e-3):
    raise ValueError("Non-zero neighbour-proportion rows do not sum to approximately 1.")

print(
    f"ring={SELECTED_RING}: retained {len(neighbour_proportions):,} non-zero neighbourhoods; "
    f"removed {(~valid_neighbourhoods).sum():,} all-zero rows."
)


# %% Standardise subtype proportions and calculate PCA
if neighbour_proportions.shape[1] < 2:
    raise ValueError("At least two subtype features are required for PCA and clustering.")

scaled_proportions = StandardScaler().fit_transform(neighbour_proportions)
n_components = min(MAX_PCS, scaled_proportions.shape[0], scaled_proportions.shape[1])
if n_components < 2:
    raise ValueError("At least two PCA components are required for CN clustering.")

pca_model = PCA(n_components=n_components, svd_solver="randomized", random_state=RANDOM_STATE)
pca_scores = pca_model.fit_transform(scaled_proportions)

pca_variance = pd.DataFrame(
    {
        "PC": [f"PC{i}" for i in range(1, n_components + 1)],
        "explained_variance_ratio": pca_model.explained_variance_ratio_,
        "cumulative_explained_variance_ratio": np.cumsum(pca_model.explained_variance_ratio_),
    }
)
pca_variance.to_csv(
    OUTPUT_DIR / f"pca_variance_square_ring_{SELECTED_RING}.csv",
    index=False,
    float_format="%.6f",
)


valid_k_values = [k for k in K_VALUES if 2 <= k < len(pca_scores)]
if not valid_k_values:
    raise ValueError("No valid k values remain for the available number of cells.")


# Evaluate candidate k on a fixed silhouette subsample.
evaluation = []
for k in valid_k_values:
    candidate = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
    labels = candidate.fit_predict(pca_scores)
    silhouette = silhouette_score(pca_scores, labels, sample_size=min(MAX_CELLS_FOR_SILHOUETTE, len(labels)), random_state=RANDOM_STATE)
    evaluation.append({"k": k, "inertia": candidate.inertia_, "silhouette": silhouette})
pd.DataFrame(evaluation).to_csv(OUTPUT_DIR / f"kmeans_evaluation_square_ring_{SELECTED_RING}.csv", index=False)

# Fit final k-means; raw IDs must be aligned to published compartment identities.
if SELECTED_K is None:
    raise ValueError(
        "SELECTED_K is None. Set it after reviewing kmeans_evaluation_square_ring_*.csv, "
        "then run this final section."
    )
if SELECTED_K not in valid_k_values:
    raise ValueError(f"SELECTED_K must be one of {valid_k_values}.")

final_kmeans = KMeans(n_clusters=SELECTED_K, n_init=20, random_state=RANDOM_STATE)
initial_cn = pd.Series(
    [f"K{label + 1}" for label in final_kmeans.fit_predict(pca_scores)],
    index=neighbour_proportions.index,
)
final_cn = initial_cn.map(CN_MERGE_MAP).fillna(initial_cn).rename("raw_cluster")

cn_labels = pd.DataFrame({"raw_cluster": final_cn})
cn_labels.index.name = "cell_id"
cn_labels.to_csv(
    OUTPUT_DIR / f"cellular_neighborhood_labels_square_ring_{SELECTED_RING}_k_{SELECTED_K}.csv"
)

cluster_counts = final_cn.value_counts().rename_axis("CN").rename("n_cells")
cluster_counts.to_csv(
    OUTPUT_DIR / f"cn_cell_counts_square_ring_{SELECTED_RING}_k_{SELECTED_K}.csv"
)
print(f"Saved CN labels for {len(cn_labels):,} cells in: {OUTPUT_DIR}")
