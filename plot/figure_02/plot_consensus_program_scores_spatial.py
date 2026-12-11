# Figures: Fig. 2g
# Plot seven consensus program scores on tissue coordinates.

from __future__ import annotations

# %% 1. Imports and paths

import math
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(
    "."
).resolve()

PROGRAM_GENES_CSV = (
    PROJECT_ROOT
    / "data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/"
    "cross_cluster_program_top50_genes_long.csv"
)
SCORE_ROOT = (
    PROJECT_ROOT
    / "data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/"
    "cross_cluster_program_scores_h5ad"
)
SCORE_DIR = SCORE_ROOT / "scores"
OUTPUT_DIR = Path("results/figures/NMF_MP/GSVA/MP_cluster/spatial_plots")
INTEGRATED_OBS_CSV = (
    PROJECT_ROOT / "data/h5ad/100samples_integrated_obs.csv"
)


# %% 2. User configuration
UMI_COLUMN = "nUMI"
MIN_UMIS_TO_PLOT = 20


SAMPLES_TO_PLOT: list[str] | None = None


PROGRAMS_TO_PLOT: list[str] | None = None

MARKER_SIZE = 0.25
DPI = 1000
N_COLUMNS = 4
SCORE_CMAP = "RdBu_r"
QUANTILES = (0.025, 0.975)


SCORE_SCALING = "sample_global_quantile"


# %% 3. Input helpers
def normalise_text(values):
    return values.astype("string").str.strip()


def load_program_names() -> list[str]:
    table = pd.read_csv(PROGRAM_GENES_CSV, low_memory=False)
    if "program_class" not in table.columns:
        raise KeyError(f"program_class is absent from {PROGRAM_GENES_CSV}")
    names = list(
        dict.fromkeys(normalise_text(table["program_class"]).dropna().tolist())
    )
    if len(names) != 7:
        raise ValueError(
            f"Expected seven consensus programs, found {len(names)}: {names}"
        )
    return names


def load_umi_metadata() -> pd.Series:
    'Load one unique nUMI value per 8 um bin, indexed by h5ad barcode.'
    if not INTEGRATED_OBS_CSV.is_file():
        raise FileNotFoundError(
            f"Integrated obs file does not exist: {INTEGRATED_OBS_CSV}"
        )
    obs = pd.read_csv(INTEGRATED_OBS_CSV, index_col=0, low_memory=False)
    obs.index = normalise_text(pd.Series(obs.index)).to_numpy()
    if not obs.index.is_unique:
        examples = obs.index[obs.index.duplicated()].unique()[:10].tolist()
        raise ValueError(f"Integrated obs has duplicate barcode indices: {examples}")
    if UMI_COLUMN not in obs.columns:
        raise KeyError(
            f"Integrated obs lacks {UMI_COLUMN!r}. Available columns: "
            f"{obs.columns.tolist()}"
        )
    umi = pd.to_numeric(obs[UMI_COLUMN], errors="coerce")
    umi.name = UMI_COLUMN
    return umi


def filter_low_umi_bins(
    frame: pd.DataFrame,
    umi_by_barcode: pd.Series,
) -> tuple[pd.DataFrame, dict[str, int]]:
    if "barcode" not in frame.columns:
        raise KeyError("Score table lacks the 'barcode' column.")
    barcodes = normalise_text(frame["barcode"])
    matched_umis = umi_by_barcode.reindex(barcodes).to_numpy(dtype=float)
    keep = np.isfinite(matched_umis) & (matched_umis >= MIN_UMIS_TO_PLOT)
    statistics = {
        "n_bins_before_filter": len(frame),
        "n_bins_matched": int(np.isfinite(matched_umis).sum()),
        "n_bins_retained": int(keep.sum()),
        "n_bins_unmatched": int((~np.isfinite(matched_umis)).sum()),
    }
    if not keep.any():
        raise ValueError(
            f"No bins remain after {UMI_COLUMN} >= {MIN_UMIS_TO_PLOT}; "
            f"matched {statistics['n_bins_matched']}/"
            f"{statistics['n_bins_before_filter']} barcodes."
        )
    filtered = frame.loc[keep].copy()
    filtered[UMI_COLUMN] = matched_umis[keep]
    return filtered, statistics


def find_score_file(sample_id: str) -> Path:
    candidates = [
        SCORE_DIR / f"{sample_id}.parquet",
        SCORE_DIR / f"{sample_id}.csv.gz",
        SCORE_DIR / f"{sample_id}.csv",
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path
    raise FileNotFoundError(
        f"No non-empty score table found for {sample_id!r} in {SCORE_DIR}"
    )


def read_score_table(path: Path) -> pd.DataFrame:
    if path.name.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def get_coordinate_columns(frame: pd.DataFrame) -> tuple[str, str]:
    for x_column, y_column in (
        ("pxl_col_in_fullres", "pxl_row_in_fullres"),
        ("array_col", "array_row"),
        ("x", "y"),
    ):
        if {x_column, y_column}.issubset(frame.columns):
            return x_column, y_column
    raise KeyError(
        "No recognised coordinate columns. Score-table columns are: "
        f"{frame.columns.tolist()}"
    )


def discover_samples() -> list[str]:
    if SAMPLES_TO_PLOT is not None:
        return list(dict.fromkeys(map(str, SAMPLES_TO_PLOT)))
    return sorted(
        {path.stem for path in SCORE_DIR.glob("*.parquet")}
        | {
            path.name.removesuffix(".csv.gz")
            for path in SCORE_DIR.glob("*.csv.gz")
        }
        | {path.stem for path in SCORE_DIR.glob("*.csv")}
    )


# %% 4. Colour-limit and title helpers
def symmetric_limits(values: np.ndarray) -> tuple[float, float]:
    'Return robust symmetric limits around the biologically meaningful zero.'
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -1.0, 1.0
    low, high = np.quantile(finite, QUANTILES)
    limit = max(abs(float(low)), abs(float(high)))
    if limit == 0:
        limit = 1e-6
    return -limit, limit


def nice_program_title(program: str) -> str:
    suffix = " program"
    return program[: -len(suffix)] if program.lower().endswith(suffix) else program


# %% 5. Seven-panel continuous score map; PNG only
def plot_program_panels(
    frame: pd.DataFrame,
    sample_id: str,
    program_names: list[str],
    x_column: str,
    y_column: str,
    png_path: Path,
) -> None:
    x = pd.to_numeric(frame[x_column], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(frame[y_column], errors="coerce").to_numpy(dtype=float)
    valid_xy = np.isfinite(x) & np.isfinite(y)
    if not valid_xy.any():
        raise ValueError(f"{sample_id}: all spatial coordinates are missing")

    score_arrays = {
        program: pd.to_numeric(frame[program], errors="coerce").to_numpy(dtype=float)
        for program in program_names
    }
    valid_scaling_modes = {"per_program_quantile", "sample_global_quantile"}
    if SCORE_SCALING not in valid_scaling_modes:
        raise ValueError(f"SCORE_SCALING must be one of {sorted(valid_scaling_modes)}")

    if SCORE_SCALING == "sample_global_quantile":
        finite_arrays = [
            values[valid_xy & np.isfinite(values)]
            for values in score_arrays.values()
            if (valid_xy & np.isfinite(values)).any()
        ]
        global_limits = symmetric_limits(np.concatenate(finite_arrays))
    else:
        global_limits = None

    n_columns = min(N_COLUMNS, len(program_names))
    n_rows = math.ceil(len(program_names) / n_columns)
    figure = plt.figure(
        figsize=(3.15 * n_columns + 0.85, 3.1 * n_rows + 0.65),
        layout="constrained",
    )
    grid = figure.add_gridspec(
        nrows=n_rows,
        ncols=n_columns + 1,
        width_ratios=[1.0] * n_columns + [0.055],
        wspace=0.05,
        hspace=0.13,
    )
    axes = [
        figure.add_subplot(grid[row, column])
        for row in range(n_rows)
        for column in range(n_columns)
    ]
    colour_axis = figure.add_subplot(grid[:, -1])
    cmap = plt.get_cmap(SCORE_CMAP)
    last_norm = None

    for axis, program in zip(axes, program_names):
        values = score_arrays[program]
        valid = valid_xy & np.isfinite(values)
        if not valid.any():
            axis.set_title(f"{nice_program_title(program)}\n(no finite scores)")
            axis.axis("off")
            continue

        limits = global_limits or symmetric_limits(values[valid])
        norm = mpl.colors.TwoSlopeNorm(vmin=limits[0], vcenter=0.0, vmax=limits[1])

        order = np.argsort(np.abs(values[valid]))
        axis.scatter(
            x[valid][order],
            y[valid][order],
            c=values[valid][order],
            cmap=cmap,
            norm=norm,
            marker="s",
            s=MARKER_SIZE,
            linewidths=0,
            edgecolors="none",
            rasterized=True,
        )
        axis.set_title(nice_program_title(program), fontsize=10, loc="left", pad=3)
        axis.set_aspect("equal", adjustable="box")
        axis.invert_yaxis()
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        last_norm = norm

    for axis in axes[len(program_names) :]:
        axis.axis("off")

    if last_norm is None:
        colour_axis.axis("off")
    elif SCORE_SCALING == "per_program_quantile":
        display_norm = mpl.colors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
        colourbar = figure.colorbar(
            mpl.cm.ScalarMappable(norm=display_norm, cmap=cmap),
            cax=colour_axis,
        )
        colourbar.set_ticks([-1, 0, 1])
        colourbar.set_ticklabels(["Low", "0", "High"])
        colourbar.set_label(
            "Program score\n(each program: symmetric q1–q99)",
            rotation=270,
            labelpad=18,
        )
    else:
        colourbar = figure.colorbar(
            mpl.cm.ScalarMappable(norm=last_norm, cmap=cmap),
            cax=colour_axis,
        )
        colourbar.set_label("Program score", rotation=270, labelpad=14)

    figure.suptitle(
        f"{sample_id}: consensus program scores",
        x=0.01,
        ha="left",
        fontsize=14,
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor="white",
    )
    plt.close(figure)


# %% 6. Select score tables and create PNG figures
if not SCORE_DIR.is_dir():
    raise FileNotFoundError(f"Score directory does not exist: {SCORE_DIR}")
if MIN_UMIS_TO_PLOT < 0:
    raise ValueError("MIN_UMIS_TO_PLOT must be non-negative")

all_program_names = load_program_names()
if PROGRAMS_TO_PLOT is None:
    selected_programs = all_program_names
else:
    missing_programs = sorted(set(PROGRAMS_TO_PLOT).difference(all_program_names))
    if missing_programs:
        raise KeyError(f"Unknown requested programs: {missing_programs}")
    selected_programs = list(PROGRAMS_TO_PLOT)

samples = discover_samples()
if not samples:
    raise ValueError(f"No score tables were found in {SCORE_DIR}")

umi_by_barcode = load_umi_metadata()
print(
    f"Loaded nUMI for {len(umi_by_barcode):,} bins; plotting "
    f"{UMI_COLUMN} >= {MIN_UMIS_TO_PLOT}"
)

for sample_number, sample_id in enumerate(samples, start=1):
    score_path = find_score_file(sample_id)
    score_table = read_score_table(score_path)
    missing_columns = sorted(set(selected_programs).difference(score_table.columns))
    if missing_columns:
        raise KeyError(f"{score_path} lacks program columns: {missing_columns}")

    score_table, umi_stats = filter_low_umi_bins(score_table, umi_by_barcode)
    x_column, y_column = get_coordinate_columns(score_table)
    sample_output_dir = OUTPUT_DIR / sample_id
    print(
        f"[{sample_number}/{len(samples)}] {sample_id}: "
        f"{umi_stats['n_bins_retained']:,}/"
        f"{umi_stats['n_bins_before_filter']:,} bins retained; "
        f"unmatched={umi_stats['n_bins_unmatched']:,}; "
        f"programs={len(selected_programs)}; source={score_path.name}"
    )
    plot_program_panels(
        score_table,
        sample_id,
        selected_programs,
        x_column,
        y_column,
        sample_output_dir / "consensus_program_scores.png",
    )

print(f"Finished. PNG figures are under: {OUTPUT_DIR}")
