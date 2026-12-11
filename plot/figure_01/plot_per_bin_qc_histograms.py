# Figures: Extended Data Fig. 1a-b
# Plot cohort-wide distributions of per-bin UMIs and detected genes.

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PER_BIN_QC = Path("data/QC/per_bin_qc.parquet")
OUT_DIR = Path("results/figures/QC")

REQUIRED_COLUMNS = ["total_umis", "detected_genes"]
TARGET_BINS = 100
CLIP_QUANTILE = 0.99
DPI = 300


def check_required_columns(df):
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s) in per-bin QC table: "
            + ", ".join(missing)
            + f". Available columns: {', '.join(df.columns.astype(str))}"
        )


def clean_values(values):
    values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    values = values[values >= 0]
    if values.size == 0:
        raise ValueError("No finite non-negative values available for plotting.")
    return values


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def nice_integer_step(max_value, target_bins):
    raw_step = max(max_value, 1) / target_bins
    if raw_step <= 1:
        return 1

    exponent = int(np.floor(np.log10(raw_step)))
    base = 10 ** exponent
    for multiplier in [1, 2, 5, 10]:
        step = multiplier * base
        if step >= raw_step:
            return int(step)

    return int(10 * base)


def integer_hist_edges(values):
    upper = float(np.quantile(values, CLIP_QUANTILE))
    upper_int = int(np.ceil(upper))
    step = nice_integer_step(upper_int, TARGET_BINS)
    last_edge = int(np.ceil(upper_int / step) * step)
    edges = np.arange(0, last_edge + step, step, dtype=int)
    if edges.size < 2:
        edges = np.array([0, 1], dtype=int)
    return edges, upper


def save_raw_histogram(values, xlabel, title, out_path):
    edges, upper = integer_hist_edges(values)
    clipped = values[values <= upper]

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.hist(clipped, bins=edges, color="#4C78A8", edgecolor="white", linewidth=0.3)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel(f"{xlabel} (shown <= p99: {upper:.0f})", fontsize=11)
    ax.set_ylabel("Number of bins", fontsize=11)
    ax.set_title(title, fontsize=12)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def save_log_histogram(values, xlabel, title, out_path):
    log_values = np.log10(values + 1)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.hist(log_values, bins=TARGET_BINS, color="#59A14F", edgecolor="white", linewidth=0.3)
    ax.set_xlabel(f"log10({xlabel} + 1)", fontsize=11)
    ax.set_ylabel("Number of bins", fontsize=11)
    ax.set_title(title, fontsize=12)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    if not PER_BIN_QC.exists():
        raise FileNotFoundError(f"Per-bin QC parquet file does not exist: {PER_BIN_QC}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    qc = pd.read_parquet(PER_BIN_QC, columns=REQUIRED_COLUMNS)
    check_required_columns(qc)
    print(f"Loaded {qc.shape[0]} bins from: {PER_BIN_QC}")

    total_umis = clean_values(qc["total_umis"])
    detected_genes = clean_values(qc["detected_genes"])

    save_raw_histogram(
        total_umis,
        xlabel="UMIs per bin",
        title="Distribution of UMIs per 8 um bin",
        out_path=OUT_DIR / "umis_per_bin_hist.pdf",
    )
    save_raw_histogram(
        detected_genes,
        xlabel="Detected genes per bin",
        title="Distribution of detected genes per 8 um bin",
        out_path=OUT_DIR / "detected_genes_per_bin_hist.pdf",
    )
    save_log_histogram(
        total_umis,
        xlabel="UMIs per bin",
        title="Log-scale distribution of UMIs per 8 um bin",
        out_path=OUT_DIR / "umis_per_bin_log10_hist.pdf",
    )
    save_log_histogram(
        detected_genes,
        xlabel="Detected genes per bin",
        title="Log-scale distribution of detected genes per 8 um bin",
        out_path=OUT_DIR / "detected_genes_per_bin_log10_hist.pdf",
    )


if __name__ == "__main__":
    main()


