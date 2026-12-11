# Figures: Fig. 3h
# Calculate epithelial-to-nearest-subtype spatial distances.

import pandas as pd
import warnings
from scipy.spatial import cKDTree
import numpy as np
import re


def calcul_promixity(obs, center_cell, neighbor_cell, k=1):
    center_obs = obs[obs['subtype'] == center_cell].copy()
    neighbor_obs = obs[obs['subtype'] == neighbor_cell]

    center_cell_coords = center_obs[['array_row', 'array_col']].values
    neighbor_cell_coords = neighbor_obs[['array_row', 'array_col']].values

    if len(center_cell_coords) > 0 and len(neighbor_cell_coords) > 0:
        tree = cKDTree(neighbor_cell_coords)
        distances, indices = tree.query(center_cell_coords, k)

    else:
        distances = np.full(len(center_obs), np.nan)

    center_obs[f"{neighbor_cell}_promixity"] = list(distances.round(2))

    return center_obs

def parse_numbers(s):
    numbers = re.findall(r'\b\d+\.\d+\b', s)
    return [float(num) for num in numbers]


raw_obs = pd.read_csv("data/h5ad/100samples_integrated_obs.csv",index_col=0)
raw_obs = raw_obs[raw_obs["nUMI"]>=20]

all_sample_id = raw_obs["sample"].unique().tolist()
raw_obs_distance = raw_obs.copy()


cell_type = "CD8"
print(f"processing {cell_type} \n --------")
cell_type_promixity = f'{cell_type}_promixity'

raw_obs_distance[cell_type_promixity] = None

for sample in all_sample_id:
    print(f"----- processing {sample} -----")
    sample_obs = raw_obs[raw_obs["sample"]==sample]
    Malignant_promixity_obs = calcul_promixity(sample_obs, "Epithelial", cell_type, 1)
    raw_obs_distance[cell_type_promixity].update(Malignant_promixity_obs[cell_type_promixity])

malignant_obs = raw_obs_distance[raw_obs_distance["subtype"]=="Epithelial"]
raw_obs[cell_type_promixity] = malignant_obs[cell_type_promixity]


cell_type = "CD4"
print(f"processing {cell_type} \n --------")
cell_type_promixity = f'{cell_type}_promixity'

raw_obs_distance[cell_type_promixity] = None

for sample in all_sample_id:
    print(f"----- processing {sample} -----")
    sample_obs = raw_obs[raw_obs["sample"]==sample]
    Malignant_promixity_obs = calcul_promixity(sample_obs, "Epithelial", cell_type, 1)
    raw_obs_distance[cell_type_promixity].update(Malignant_promixity_obs[cell_type_promixity])

malignant_obs = raw_obs_distance[raw_obs_distance["subtype"]=="Epithelial"]
raw_obs[cell_type_promixity] = malignant_obs[cell_type_promixity]


cell_type = "NK"
print(f"processing {cell_type} \n --------")
cell_type_promixity = f'{cell_type}_promixity'

raw_obs_distance[cell_type_promixity] = None

for sample in all_sample_id:
    print(f"----- processing {sample} -----")
    sample_obs = raw_obs[raw_obs["sample"]==sample]
    Malignant_promixity_obs = calcul_promixity(sample_obs, "Epithelial", cell_type, 1)
    raw_obs_distance[cell_type_promixity].update(Malignant_promixity_obs[cell_type_promixity])

malignant_obs = raw_obs_distance[raw_obs_distance["subtype"]=="Epithelial"]
raw_obs[cell_type_promixity] = malignant_obs[cell_type_promixity]


cell_type = "B"
print(f"processing {cell_type} \n --------")
cell_type_promixity = f'{cell_type}_promixity'

raw_obs_distance[cell_type_promixity] = None

for sample in all_sample_id:
    print(f"----- processing {sample} -----")
    sample_obs = raw_obs[raw_obs["sample"]==sample]
    Malignant_promixity_obs = calcul_promixity(sample_obs, "Epithelial", cell_type, 1)
    raw_obs_distance[cell_type_promixity].update(Malignant_promixity_obs[cell_type_promixity])

malignant_obs = raw_obs_distance[raw_obs_distance["subtype"]=="Epithelial"]
raw_obs[cell_type_promixity] = malignant_obs[cell_type_promixity]


cell_type = "Macrophage"
print(f"processing {cell_type} \n --------")
cell_type_promixity = f'{cell_type}_promixity'

raw_obs_distance[cell_type_promixity] = None

for sample in all_sample_id:
    print(f"----- processing {sample} -----")
    sample_obs = raw_obs[raw_obs["sample"]==sample]
    Malignant_promixity_obs = calcul_promixity(sample_obs, "Epithelial", cell_type, 1)
    raw_obs_distance[cell_type_promixity].update(Malignant_promixity_obs[cell_type_promixity])

malignant_obs = raw_obs_distance[raw_obs_distance["subtype"]=="Epithelial"]
raw_obs[cell_type_promixity] = malignant_obs[cell_type_promixity]


cell_type = "Fibroblast"
print(f"processing {cell_type} \n --------")
cell_type_promixity = f'{cell_type}_promixity'

raw_obs_distance[cell_type_promixity] = None

for sample in all_sample_id:
    print(f"----- processing {sample} -----")
    sample_obs = raw_obs[raw_obs["sample"]==sample]
    Malignant_promixity_obs = calcul_promixity(sample_obs, "Epithelial", cell_type, 1)
    raw_obs_distance[cell_type_promixity].update(Malignant_promixity_obs[cell_type_promixity])

malignant_obs = raw_obs_distance[raw_obs_distance["subtype"]=="Epithelial"]
raw_obs[cell_type_promixity] = malignant_obs[cell_type_promixity]


epithelial_obs = raw_obs[raw_obs["subtype"]=="Epithelial"].copy()
epithelial_obs.to_csv("data/neighbor/spatial_subtype/celltype_proximity2epi_obs.csv")
