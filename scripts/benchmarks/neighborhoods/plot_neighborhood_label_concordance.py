# Figures: Supplementary Fig. 2b
# Compare neighborhood composition similarity across window sizes.

# %% Imports
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import seaborn as sns


# %% Settings
INPUT_DIR = Path("data/neighbor/celltype_proportions")
OUTPUT_DIR = INPUT_DIR / "similarity"
RINGS = [1, 2, 3, 4, 5]


CENTER_SUBTYPE_ORDER = None


# %% Read and align the five mean-composition tables
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

mean_tables = {}
for ring in RINGS:
    input_file = INPUT_DIR / f"mean_subtype_neighbor_proportions_square_ring_{ring}.csv"
    if not input_file.exists():
        raise FileNotFoundError(f"Mean neighbour-composition file not found: {input_file}")

    table = pd.read_csv(input_file, index_col=0)
    table.index = table.index.astype(str)
    table.columns = table.columns.astype(str)
    if table.index.has_duplicates or table.columns.has_duplicates:
        raise ValueError(f"Duplicate subtype labels in {input_file.name}.")
    mean_tables[ring] = table

first_table = mean_tables[RINGS[0]]
centre_subtypes = (
    pd.Index(CENTER_SUBTYPE_ORDER, dtype=str)
    if CENTER_SUBTYPE_ORDER is not None
    else first_table.index
)
neighbour_subtypes = first_table.columns

for ring, table in mean_tables.items():
    missing_centres = centre_subtypes.difference(table.index)
    missing_neighbours = neighbour_subtypes.difference(table.columns)
    if len(missing_centres) or len(missing_neighbours):
        raise ValueError(
            f"Subtype labels in ring {ring} do not match ring {RINGS[0]}. "
            f"Missing centre types: {missing_centres.tolist()}; "
            f"missing neighbour types: {missing_neighbours.tolist()}"
        )
    mean_tables[ring] = table.reindex(index=centre_subtypes, columns=neighbour_subtypes)


# %% Build a ring × centre-subtype feature matrix and calculate Spearman similarity
feature_blocks = []
feature_labels = []
for ring in RINGS:
    feature_blocks.append(mean_tables[ring])
    feature_labels.extend([(ring, subtype) for subtype in centre_subtypes])

feature_matrix = pd.concat(feature_blocks, axis=0)
feature_matrix.index = pd.MultiIndex.from_tuples(
    feature_labels, names=["ring", "centre_subtype"]
)


similarity = feature_matrix.T.corr(method="spearman")
similarity.to_csv(OUTPUT_DIR / "ring_center_subtype_spearman_similarity.csv", float_format="%.6f")

plot_order = pd.DataFrame(feature_labels, columns=["ring", "centre_subtype"])
plot_order.to_csv(OUTPUT_DIR / "ring_center_subtype_plot_order.csv", index=False)


# %% Plot an annotated similarity heatmap, matching the reference layout
ring_palette = dict(zip(RINGS, sns.color_palette("YlOrRd", n_colors=len(RINGS))))
centre_palette = dict(
    zip(centre_subtypes, sns.color_palette("tab20", n_colors=len(centre_subtypes)))
)

column_colors = pd.DataFrame(
    {
        "Neighbourhood ring": [ring_palette[ring] for ring, _ in feature_labels],
        "Centre cell type": [centre_palette[subtype] for _, subtype in feature_labels],
    },
    index=similarity.columns,
)

heatmap = sns.clustermap(
    similarity,
    row_cluster=False,
    col_cluster=False,
    col_colors=column_colors,
    xticklabels=False,
    yticklabels=False,
    cmap="vlag",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0,
    dendrogram_ratio=(0.01, 0.01),
    cbar_pos=(0.82, 0.26, 0.025, 0.45),
    figsize=(15, 11),
)

heatmap.ax_heatmap.set_title("Spearman similarity of mean neighbourhood compositions", pad=28)
heatmap.ax_heatmap.set_xlabel("")
heatmap.ax_heatmap.set_ylabel("")
heatmap.cax.set_title("Spearman\ncorrelation", pad=10)


n_centre_subtypes = len(centre_subtypes)
for boundary in range(n_centre_subtypes, len(feature_labels), n_centre_subtypes):
    heatmap.ax_heatmap.axhline(boundary, color="black", linewidth=0.4)
    heatmap.ax_heatmap.axvline(boundary, color="black", linewidth=0.4)

ring_handles = [Patch(color=ring_palette[ring], label=f"ring {ring}") for ring in RINGS]
centre_handles = [
    Patch(color=centre_palette[subtype], label=subtype) for subtype in centre_subtypes
]
ring_legend = heatmap.ax_heatmap.legend(
    handles=ring_handles,
    title="Neighbourhood ring",
    bbox_to_anchor=(1.36, 1.00),
    loc="upper left",
    frameon=False,
)
heatmap.ax_heatmap.add_artist(ring_legend)
heatmap.ax_heatmap.legend(
    handles=centre_handles,
    title="Centre cell type",
    bbox_to_anchor=(1.36, 0.64),
    loc="upper left",
    frameon=False,
)

heatmap.fig.savefig(
    OUTPUT_DIR / "ring_center_subtype_spearman_similarity_heatmap.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(heatmap.fig)

print(f"Saved Spearman similarity matrix and heatmap to: {OUTPUT_DIR}")
