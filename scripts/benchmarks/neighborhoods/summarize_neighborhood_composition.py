# Figures: Supplementary Fig. 2a
# Summarize mean neighbor composition by center subtype and window.

# %% Imports
from pathlib import Path

import pandas as pd


# %% Settings
OBS_FILE = "data/h5ad/100samples_integrated_obs.csv"
NEIGHBOUR_PROPORTION_DIR = "data/neighbor/celltype_proportions"
OUTPUT_DIR = NEIGHBOUR_PROPORTION_DIR

MIN_NUMI = 20
RINGS = [1, 2, 3, 4, 5]
ANNOTATION_COL = "subtype"


# %% Read centre-cell subtypes and apply the same nUMI filter as before
obs = pd.read_csv(OBS_FILE, index_col=0)
if "nUMI" not in obs.columns or ANNOTATION_COL not in obs.columns:
    raise ValueError(f"The obs file must contain 'nUMI' and '{ANNOTATION_COL}' columns.")

obs = obs.loc[obs["nUMI"].ge(MIN_NUMI) & obs[ANNOTATION_COL].notna()].copy()
obs.index = obs.index.astype(str)
subtype_order = pd.Index(obs[ANNOTATION_COL].unique(), name="centre_subtype")

print(f"Retained {len(obs):,} cells with nUMI >= {MIN_NUMI} and a subtype annotation.")


# %% Calculate and save mean proportions for each ring
proportion_dir = Path(NEIGHBOUR_PROPORTION_DIR)
output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

for ring in RINGS:
    input_file = proportion_dir / f"subtype_neighbor_proportions_square_ring_{ring}.csv"
    if not input_file.exists():
        raise FileNotFoundError(f"Neighbour-proportion file not found: {input_file}")


    neighbour_proportions = pd.read_csv(input_file, index_col=0)
    neighbour_proportions.index = neighbour_proportions.index.astype(str)

    common_cells = obs.index.intersection(neighbour_proportions.index, sort=False)
    if common_cells.empty:
        raise ValueError(f"No shared cell IDs between obs and {input_file.name}.")
    if len(common_cells) != len(obs):
        print(
            f"ring={ring}: using {len(common_cells):,}/{len(obs):,} cells shared with the proportion file."
        )

    centre_subtypes = obs.loc[common_cells, ANNOTATION_COL]
    neighbour_proportions = neighbour_proportions.loc[common_cells]


    neighbour_proportions = neighbour_proportions.reindex(
        columns=subtype_order, fill_value=0.0
    )
    mean_proportions = neighbour_proportions.groupby(centre_subtypes, observed=True).mean()
    mean_proportions = mean_proportions.reindex(index=subtype_order, fill_value=0.0)
    mean_proportions.index.name = "centre_subtype"
    mean_proportions.columns.name = "neighbour_subtype"

    output_file = output_dir / f"mean_subtype_neighbor_proportions_square_ring_{ring}.csv"
    mean_proportions.to_csv(output_file, float_format="%.6f")
    print(f"ring={ring}: saved {output_file}")
