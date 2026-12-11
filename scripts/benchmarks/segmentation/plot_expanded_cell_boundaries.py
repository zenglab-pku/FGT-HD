# Figures: Supplementary Fig. 1g
# Overlay expanded cell segmentation boundaries on H&E images.

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import anndata as ad
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage.segmentation import find_boundaries

_last_step_time = perf_counter()


def log_step(message):
    global _last_step_time
    now = perf_counter()
    print(f"[{now:.1f}s | +{now - _last_step_time:.1f}s] {message}", flush=True)
    _last_step_time = now


def ensure_rgb(img):
    img = np.asarray(img)
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.ndim == 3 and img.shape[-1] == 4:
        return img[..., :3]
    if img.ndim == 3 and img.shape[-1] == 3:
        return img
    raise ValueError(f"Unsupported image shape: {img.shape}")


def normalize_for_display(img):
    img = img.astype(np.float32)
    p1, p99 = np.percentile(img, [1, 99.8])
    img = np.clip((img - p1) / max(p99 - p1, 1e-6), 0, 1)
    return img


def read_he_crop(source_tif, bbox):
    x0, y0, x1, y1 = bbox

    try:
        log_step(f"Trying tifffile.memmap for H&E crop: {source_tif}")
        arr = tifffile.memmap(source_tif)
        crop = np.asarray(arr[y0:y1, x0:x1])
        log_step(f"Read H&E crop by memmap: shape={crop.shape}, dtype={crop.dtype}")
    except Exception:
        log_step("memmap failed; falling back to tifffile.imread full image")
        img = tifffile.imread(source_tif)
        crop = img[y0:y1, x0:x1]
        log_step(f"Read H&E crop by full imread fallback: shape={crop.shape}, dtype={crop.dtype}")

    return ensure_rgb(crop)


def draw_one_h5ad(
    h5ad_path: Path,
    downsample: int = 2,
    boundary_color=np.array([1.0, 0.95, 0.05]),
    boundary_alpha: float = 0.75,
    show_centroids: bool = False,
    centroid_alpha: float = 0.75,
    out_png: Path | None = None,
    dpi: int = 900,
) -> Path:
    log_step(f"Reading h5ad: {h5ad_path}")
    adata = ad.read_h5ad(h5ad_path)
    log_step(f"Loaded adata: shape={adata.shape}, n_obs={adata.n_obs}, n_vars={adata.n_vars}")

    label_tif_path = Path(adata.uns["label_tif_path"])
    source_tif_path = Path(adata.uns["source_tif"])

    log_step(f"Reading label tif: {label_tif_path}")
    labels = tifffile.imread(label_tif_path)
    log_step(
        f"Loaded labels: shape={labels.shape}, dtype={labels.dtype}, max_label={int(labels.max())}"
    )

    bbox_dict = adata.uns["crop_bbox_fullres"]
    bbox = (
        int(bbox_dict["x0"]),
        int(bbox_dict["y0"]),
        int(bbox_dict["x1"]),
        int(bbox_dict["y1"]),
    )

    log_step(f"Reading H&E crop from source tif: {source_tif_path}")
    he_crop = read_he_crop(source_tif_path, bbox)

    log_step("Filtering labels to cells present in adata.obs['stardist_label']")
    valid_labels = set(adata.obs["stardist_label"].astype(int).to_numpy())
    labels_keep = labels.copy()
    labels_keep[~np.isin(labels_keep, list(valid_labels))] = 0
    log_step(
        f"Filtered labels: valid_cells={len(valid_labels)}, "
        f"remaining_pixels={(labels_keep > 0).sum()}"
    )

    log_step(f"Downsampling labels and H&E by factor {downsample}")
    labels_small = labels_keep[::downsample, ::downsample]
    he_small = he_crop[::downsample, ::downsample]
    log_step(f"Downsampled arrays: labels_small={labels_small.shape}, he_small={he_small.shape}")

    log_step("Normalizing H&E for display")
    he_small = normalize_for_display(he_small)

    log_step("Computing cell boundaries")
    boundaries = find_boundaries(labels_small, mode="outer")
    log_step(f"Computed boundaries: boundary_pixels={boundaries.sum()}")

    log_step("Blending boundaries onto H&E")
    overlay = he_small.copy()
    overlay[boundaries] = (
        (1 - boundary_alpha) * overlay[boundaries] + boundary_alpha * boundary_color
    )

    if out_png is None:
        out_png = h5ad_path.with_name(h5ad_path.stem + "_HE_cyto_boundary_overlay.png")

    log_step("Creating matplotlib figure")
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(overlay)

    if show_centroids:
        log_step("Adding cell centroid scatter")
        x0, y0 = bbox[0], bbox[1]
        coords = adata.obsm["spatial"]
        x_crop = (coords[:, 0] - x0) / downsample
        y_crop = (coords[:, 1] - y0) / downsample
        ax.scatter(x_crop, y_crop, s=0.5, c="cyan", alpha=centroid_alpha)

    ax.axis("off")
    ax.set_title(f"{adata.uns.get('sample', h5ad_path.stem)} | {adata.uns.get('parameter_tag', '')}")
    fig.tight_layout()
    log_step(f"Saving figure: {out_png}")
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log_step("Finished")

    return Path(out_png)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw whole-cell (cytoplasm-expanded) boundaries on H&E from cyto h5ad outputs."
    )
    parser.add_argument(
        "--h5ad",
        nargs="+",
        required=True,
        help="Path(s) to the cyto h5ad file(s) produced by benchmark_cell_boundary_expansion.py.",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Override output directory.")
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--boundary-color", default="yellow", help="Color name or R,G,B tuple.")
    parser.add_argument("--boundary-alpha", type=float, default=0.75)
    parser.add_argument("--show-centroids", action="store_true")
    parser.add_argument("--dpi", type=int, default=900)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matplotlib.use("Agg")

    if args.boundary_color.startswith("("):
        boundary_color = np.array(
            [float(x) for x in args.boundary_color.strip("() ").split(",")]
        )
    else:
        import matplotlib.colors as mcolors

        boundary_color = np.array(mcolors.to_rgb(args.boundary_color))

    for h5ad_path in args.h5ad:
        h5ad_path = Path(h5ad_path)
        out_png = h5ad_path.with_name(h5ad_path.stem + "_HE_cyto_boundary_overlay.png")

        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out_png = args.out_dir / out_png.name

        print(f"\n########## {h5ad_path} ##########", flush=True)
        saved = draw_one_h5ad(
            h5ad_path=h5ad_path,
            downsample=args.downsample,
            boundary_color=boundary_color,
            boundary_alpha=args.boundary_alpha,
            show_centroids=args.show_centroids,
            out_png=out_png,
            dpi=args.dpi,
        )
        print("saved:", saved)


if __name__ == "__main__":
    main()
