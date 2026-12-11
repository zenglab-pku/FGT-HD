# Figures: Fig. 2b-c; Extended Data Fig. 2
# Integrate curated compartment labels and export sample and cell-type composition.

import argparse
from pathlib import Path
import pandas as pd

COMPARTMENTS = [f"CN{i}" for i in range(1, 11)]
CELL_TYPES = ["NK", "CD4", "CD8", "B", "DC", "Mast", "Neutrophil", "Monocyte", "Macrophage", "Endothelial", "Pericyte", "SMC", "Fibroblast", "Epithelial", "Others"]
NAMES = dict(zip(COMPARTMENTS, ["Mixed", "SMC enriched", "Stromal enriched", "Myeloid enriched", "Endothelium enriched", "Tumor core", "Necrosis", "B/plasma-enriched", "Immune infiltrated", "Immune aggregates"]))


def integrate(obs, labels, mapping=None):
    if obs.index.has_duplicates or labels.index.has_duplicates:
        raise ValueError("Cell IDs must be unique.")
    if mapping is None:
        if "CN_10" not in labels:
            raise ValueError("Published labels must provide CN_10; raw clusters require --mapping.")
        curated = labels["CN_10"]
    else:
        if "raw_cluster" not in labels or not {"raw_cluster", "CN_10"}.issubset(mapping.columns):
            raise ValueError("Raw labels and mapping must provide raw_cluster; mapping must also provide CN_10.")
        if mapping["raw_cluster"].duplicated().any():
            raise ValueError("Each raw cluster requires exactly one curated label.")
        curated = labels["raw_cluster"].map(mapping.set_index("raw_cluster")["CN_10"])
        if curated.isna().any():
            raise ValueError("The supplied mapping does not cover every raw cluster.")
    if not set(curated.dropna()).issubset(COMPARTMENTS):
        raise ValueError("Curated compartment labels must be CN1 through CN10.")
    result = obs.copy()
    result["CN_10"] = curated.reindex(result.index)
    return result


def main():
    parser = argparse.ArgumentParser(description="Join curated ten-compartment identities by cell ID.")
    parser.add_argument("--obs", type=Path, default=Path("data/h5ad/100samples_integrated_obs.csv"))
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, help="Author-checked raw_cluster,CN_10 mapping for a rerun.")
    args = parser.parse_args()
    obs = pd.read_csv(args.obs, index_col=0)
    labels = pd.read_csv(args.labels, index_col=0)
    mapping = pd.read_csv(args.mapping) if args.mapping else None
    integrated = integrate(obs, labels, mapping)
    integrated.to_csv(args.obs, index_label="cell_id")
    selected = integrated.loc[integrated["nUMI"].ge(20)].dropna(subset=["CN_10"])
    output = Path("data/neighbor/CN")
    output.mkdir(parents=True, exist_ok=True)
    # Keep all ten compartment columns and all fifteen subtype rows.
    counts = pd.crosstab(selected["subtype"], selected["CN_10"]).reindex(index=CELL_TYPES, columns=COMPARTMENTS, fill_value=0)
    counts.to_csv(output / "CN_celltype_count.csv")
    transposed = counts.T
    transposed.div(transposed.sum(axis=1).replace(0, float("nan")), axis=0).to_csv(output / "CN_celltype_prop.csv")
    sample_counts = pd.crosstab(selected["sample"], selected["CN_10"]).reindex(columns=COMPARTMENTS, fill_value=0)
    sample_counts.to_csv(output / "sample_CN_count.csv")
    proportions = sample_counts.div(sample_counts.sum(axis=1), axis=0)
    proportions.rename(columns=NAMES).to_csv(output / "sample_CN_anno_prop.csv")
    subtype_counts = pd.crosstab(selected["sample"], selected["subtype"]).reindex(columns=CELL_TYPES, fill_value=0)
    subtype_counts.to_csv(output / "sample_celltype_count.csv")
    print(f"Saved labels for {integrated['CN_10'].notna().sum():,} bins and compartment summaries.")


if __name__ == "__main__":
    main()
