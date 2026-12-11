# Figures: Fig. 2a-b; Supplementary Fig. 2
# Compute subtype composition across square neighborhood windows.

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


# %% Settings
INPUT_FILE = "data/h5ad/100samples_integrated_obs.csv"
OUTPUT_DIR = "data/neighbor/celltype_proportions"

MIN_NUMI = 20
RINGS = [1,2,3,4,5]
ANNOTATION_COL = "subtype"


# %% Function: calculate neighbour subtype proportions
def calculate_neighbor_composition(obs, ring, annotation_col="subtype"):
    'Calculate proportions of cell subtypes in each square neighbourhood.'
    categories = pd.Index(obs[annotation_col].dropna().unique(), name=annotation_col)
    results = pd.DataFrame(0.0, index=obs.index, columns=categories)

    for sample, sample_obs in tqdm(obs.groupby("sample", sort=False), desc="Processing samples"):

        coordinate_to_codes = {}
        valid_sample_obs = sample_obs[sample_obs[annotation_col].notna()]
        for (array_row, array_col), group in valid_sample_obs.groupby(
            ["array_row", "array_col"], sort=False
        ):
            coordinate_to_codes[(array_row, array_col)] = categories.get_indexer(
                group[annotation_col]
            )

        for cell_id, row in tqdm(
            sample_obs.iterrows(),
            total=len(sample_obs),
            desc=f"Cells in {sample}",
            leave=False,
        ):
            neighbour_codes = [
                coordinate_to_codes[(row.array_row + d_row, row.array_col + d_col)]
                for d_row in range(-ring, ring + 1)
                for d_col in range(-ring, ring + 1)
                if (row.array_row + d_row, row.array_col + d_col) in coordinate_to_codes
            ]

            if neighbour_codes:
                counts = np.bincount(np.concatenate(neighbour_codes), minlength=len(categories))


                if pd.notna(row[annotation_col]):
                    focal_code = categories.get_loc(row[annotation_col])
                    counts[focal_code] -= 1

                total_neighbours = counts.sum()
                if total_neighbours > 0:
                    results.loc[cell_id, :] = counts / total_neighbours

    return results


# %% Read obs and filter cells
obs = pd.read_csv(INPUT_FILE, index_col=0)

required_columns = {"sample", "array_row", "array_col", "nUMI", ANNOTATION_COL}
missing_columns = required_columns.difference(obs.columns)
if missing_columns:
    raise ValueError(f"Input is missing required columns: {sorted(missing_columns)}")

obs = obs.loc[obs["nUMI"].ge(MIN_NUMI)].copy()
if obs.empty:
    raise ValueError(f"No cells remain after filtering nUMI >= {MIN_NUMI}.")

print(f"Retained {len(obs):,} cells with nUMI >= {MIN_NUMI}.")


# %% Calculate and save results for rings 1--5
output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

for ring in RINGS:
    print(f"Calculating subtype neighbour proportions for ring={ring}...")
    neighbour_proportions = calculate_neighbor_composition(
        obs, ring=ring, annotation_col=ANNOTATION_COL
    )

    output_file = output_dir / f"subtype_neighbor_proportions_square_ring_{ring}.csv"
    neighbour_proportions.to_csv(output_file, float_format="%.5f")
    print(f"Saved: {output_file}")
