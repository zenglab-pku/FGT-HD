# Figures: Fig. 3h
# Summarize epithelial-to-nearest-subtype distances per HPV-typed sample.

import pandas as pd

obs = pd.read_csv("data/neighbor/spatial_subtype/celltype_proximity2epi_obs.csv", index_col=0)
obs = obs[obs["nUMI"]>=20]
HPV_infected = [
    "S6","S47","S87","S8","S94",
    "S13","S46","S14","S73",
    "S79","S51"
]

HPV_non_infected = [
    "S64","S57","S44",
    "S95","S52","S66"
]

selected_samples = HPV_infected + HPV_non_infected
sample_obs = obs[obs["sample"].isin(selected_samples)]
cols = [
    "CD4_promixity",
    "CD8_promixity",
    "NK_promixity",
    "B_promixity",
    "Macrophage_promixity",
    "Fibroblast_promixity"
]

mean_by_sample = (
    sample_obs.groupby(["sample"])[cols]
    .mean()
)

from pathlib import Path
output_path = Path("data/HPV/celltype_proximity2epi_mean_dist_in_CC.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)
mean_by_sample.to_csv(output_path)
