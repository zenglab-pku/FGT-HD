# Figures: Supplementary Fig. 1i
# Compare marker and reference-based spatial annotations.

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def plot_spatial_celltypes(
    adata,
    annotation_key: str,
    colors: dict[str, str],
    output_path: Path,
    marker_size: float = 1.0,
    dpi: int = 1200,
):
    'Plot one observation annotation as square Visium HD bins.'
    if annotation_key not in adata.obs:
        raise KeyError(f"{annotation_key!r} is not present in adata.obs.")
    if "spatial" not in adata.obsm:
        raise KeyError("adata.obsm['spatial'] is required for spatial plotting.")
    if marker_size <= 0:
        raise ValueError("marker_size must be greater than zero.")

    plot_data = adata.obs[[annotation_key]].copy()
    plot_data["x"] = adata.obsm["spatial"][:, 0]
    plot_data["y"] = adata.obsm["spatial"][:, 1]
    plot_data["cell_type"] = plot_data[annotation_key].astype(str)

    observed_types = list(pd.unique(plot_data["cell_type"]))
    unknown_types = sorted(set(observed_types) - set(colors))
    if unknown_types:
        print(
            f"Warning: {annotation_key} contains types absent from colors_dict; "
            f"drawing them in gray: {unknown_types}"
        )
    hue_order = [cell_type for cell_type in colors if cell_type in observed_types]
    hue_order.extend(cell_type for cell_type in observed_types if cell_type not in colors)
    palette = {cell_type: colors.get(cell_type, "#bdbdbd") for cell_type in hue_order}

    fig, ax = plt.subplots(figsize=(12, 11))
    sns.scatterplot(
        data=plot_data,
        x="x",
        y="y",
        hue="cell_type",
        hue_order=hue_order,
        palette=palette,
        marker="s",
        s=marker_size,
        linewidth=0,
        edgecolor="none",
        legend="full",
        ax=ax,
    )
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.axis("off")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        title=annotation_key,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.show()
    plt.close(fig)

all_sample_id = ["S1","S68","S96","S98","S3","S7","S11","S20","S21","S22","S24",
    "S25","S27","S29","S33","S34","S39","S42","S43",
    "S54","S58","S81","S86","S88","S90","S92",
    "S26","S28","S32","S36","S37","S40","S50","S62",
    "S63","S71","S83","S91","S15","S93"]

decon_obs = pd.read_csv(
    "data/deconvolution/HGSOC/decov_adata_obs.csv",
    index_col=0,
)

for sample_id in all_sample_id:

    bin_dir = Path(
        f"data/visium_hd/{sample_id}/outs/"
        "binned_outputs/square_008um"
    )
    matrix_path = bin_dir / "filtered_feature_bc_matrix.h5"
    spatial_dir = bin_dir / "spatial"

    if not matrix_path.is_file():
        raise FileNotFoundError(f"Missing Visium HD matrix: {matrix_path}")

    adata = sc.read_10x_h5(matrix_path, gex_only=True)
    raw_barcodes = adata.obs_names.astype(str)

    parquet_path = spatial_dir / "tissue_positions.parquet"
    csv_path = spatial_dir / "tissue_positions_list.csv"
    if parquet_path.is_file():
        positions = pd.read_parquet(parquet_path)
    elif csv_path.is_file():
        positions = pd.read_csv(csv_path, header=None)
        if positions.shape[1] < 6:
            raise ValueError(f"Unexpected tissue-position CSV shape: {positions.shape}")
        positions = positions.iloc[:, :6]
        positions.columns = [
            "barcode", "in_tissue", "array_row", "array_col",
            "pxl_row_in_fullres", "pxl_col_in_fullres",
        ]
    else:
        raise FileNotFoundError(f"No tissue-position file found in {spatial_dir}")

    required_position_columns = {"barcode", "pxl_row_in_fullres", "pxl_col_in_fullres"}
    missing_position_columns = required_position_columns - set(positions.columns)
    if missing_position_columns:
        raise ValueError(f"Missing spatial columns: {sorted(missing_position_columns)}")

    positions = positions.copy()
    positions["barcode"] = positions["barcode"].astype(str)
    if positions["barcode"].duplicated().any():
        raise ValueError("Spatial-position table contains duplicate barcodes.")
    positions = positions.set_index("barcode").reindex(raw_barcodes)
    if positions[["pxl_row_in_fullres", "pxl_col_in_fullres"]].isna().any(axis=None):
        n_missing = int(positions["pxl_row_in_fullres"].isna().sum())
        raise ValueError(f"{n_missing} matrix barcodes have no spatial coordinates.")

    adata.obsm["spatial"] = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=float)
    adata.obs_names = pd.Index([f"{barcode}_{sample_id}" for barcode in raw_barcodes])

    sample_decon_obs = decon_obs.loc[decon_obs["sample"].astype(str) == sample_id].copy()
    if sample_decon_obs.empty:
        raise ValueError(f"No deconvolution rows found for sample {sample_id}.")
    if sample_decon_obs.index.duplicated().any():
        raise ValueError(f"Duplicate deconvolution indices found for sample {sample_id}.")

    required_annotation_columns = ["annotations", "first_maintype"]
    missing_annotation_columns = set(required_annotation_columns) - set(sample_decon_obs.columns)
    if missing_annotation_columns:
        raise ValueError(f"Missing annotation columns: {sorted(missing_annotation_columns)}")

    common_index = adata.obs_names[adata.obs_names.isin(sample_decon_obs.index)]
    missing_in_matrix = sample_decon_obs.index.difference(adata.obs_names)
    if len(common_index) == 0:
        raise ValueError("No overlapping indices between the raw matrix and deconvolution metadata.")
    if len(missing_in_matrix):
        examples = ", ".join(missing_in_matrix[:3])
        raise ValueError(
            f"{len(missing_in_matrix)} deconvolution rows are absent from the raw matrix "
            f"(examples: {examples}). Check the barcode_sample_id index convention."
        )

    adata = adata[common_index].copy()
    adata.obs = sample_decon_obs.loc[common_index].copy()
    if not adata.obs.index.equals(adata.obs_names):
        raise AssertionError("adata.obs index no longer matches adata.obs_names.")
    missing_labels = adata.obs[required_annotation_columns].isna().sum()
    if missing_labels.any():
        raise ValueError(f"Missing cell-type labels after alignment: {missing_labels.to_dict()}")

    print(f"{sample_id}: {adata.n_obs:,} bins retained from {len(raw_barcodes):,} matrix bins.")
    print(f"Spatial coordinates missing: 0; metadata rows unmatched: {len(missing_in_matrix)}.")

    colors_dict = {
        'NK': '#CDCE6B',
        'T': '#FFFF99',
        'B': '#00CC99',
        'Neutrophil': '#3366CC',
        'Macrophage': '#990066',
        'DC': '#FF9999',
        'Endothelial': '#FF3366',
        'Fibroblast': '#008080',
        'Mast': '#6699FF',
        'Epithelial': '#0D5886',
        'Proliferative cells': '#FF9900',
        'HSC': '#FF6666',
        'Others': 'lightgray',
    }

    output_dir = Path(
        "results/figures/deconvolution/spatial_plot"
    )

    plot_spatial_celltypes(
        adata,
        annotation_key="annotations",
        colors=colors_dict,
        output_path=output_dir / f"{sample_id}_annotations.png",
        marker_size=0.5,
    )

    plot_spatial_celltypes(
        adata,
        annotation_key="first_maintype",
        colors=colors_dict,
        output_path=output_dir / f"{sample_id}_first_maintype.png",
        marker_size=0.5,
    )

