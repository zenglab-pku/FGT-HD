# Figures: Fig. 1; Extended Data Fig. 2
# Export raw-count lineage subsets for Spotiphy annotation.

import scanpy as sc
from pathlib import Path

adata = sc.read_h5ad("data/h5ad/100samples_before_clustering.h5ad")
if "counts" not in adata.layers:
    raise ValueError("The integrated AnnData must contain raw counts in layers['counts'].")
adata.X = adata.layers["counts"].copy()
# Export the lineage subsets consumed by the reference-based workflows.
for label, filename in {"T": "T_adata", "Macrophage": "macro_adata", "DC": "DC_adata", "Fibroblast": "fibro_adata"}.items():
    subset = adata[adata.obs["annotations"].eq(label)].copy()
    if not subset.n_obs:
        raise ValueError(f"No {label} bins found.")
    subset.write_h5ad(Path("data/h5ad") / f"{filename}.h5ad")
