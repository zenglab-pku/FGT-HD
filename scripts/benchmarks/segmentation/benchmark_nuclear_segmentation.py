# Figures: Supplementary Fig. 1a-d
# Benchmark StarDist nuclei segmentation and 2-um bin assignment.

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _preparse_gpu() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--gpus", default=None)
    parser.add_argument("--worker-id", type=int, default=None)
    args, _ = parser.parse_known_args()

    if args.gpus is not None and args.worker_id is None:
        return

    if args.gpu is None:
        return

    gpu = str(args.gpu).strip()
    if gpu.lower() in {"cpu", "none", "false", "-1"}:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    elif gpu != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu


_preparse_gpu()


LOGGER_NAME = "visium_hd_stardist_crop_pipeline"

DEFAULT_BASE_DIR = "data/output"
DEFAULT_OUT_DIR = "data/segmented_hd"
DEFAULT_MODEL_NAME = "2D_versatile_he"
DEFAULT_MODEL_BASEDIR = "model/StarDist2D/2D_versatile_he"

DEFAULT_PROB_THRESH = 0.01
DEFAULT_NMS_THRESH = 0.3
DEFAULT_PROB_LIST = [0.005, 0.01, 0.02]
DEFAULT_NMS_LIST = [0.2, 0.3, 0.4]

FIXED_STARDIST_PARAMS = {
    "normalize_pmin": 1,
    "normalize_pmax": 99.8,
    "block_size": 4096,
    "context": 256,
    "min_overlap": 256,
    "n_tiles": (2, 2, 1),
}


def load_dependencies() -> None:
    global ConvexHull
    global StarDist2D
    global ad
    global binary_closing
    global disk
    global find_boundaries
    global normalize
    global np
    global pd
    global polygon
    global remove_small_holes
    global remove_small_objects
    global sc
    global sp
    global tifffile

    try:
        import anndata as ad_import
        import numpy as np_import
        import pandas as pd_import
        import scanpy as sc_import
        import scipy.sparse as sp_import
        import tifffile as tifffile_import
        from csbdeep.utils import normalize as normalize_import
        from scipy.spatial import ConvexHull as ConvexHull_import
        from skimage.draw import polygon as polygon_import
        from skimage.morphology import (
            binary_closing as binary_closing_import,
            disk as disk_import,
            remove_small_holes as remove_small_holes_import,
            remove_small_objects as remove_small_objects_import,
        )
        from skimage.segmentation import find_boundaries as find_boundaries_import
        from stardist.models import StarDist2D as StarDist2D_import
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"Missing Python dependency: {e.name}. Activate the notebook environment "
            "or install the required packages before running the pipeline."
        ) from e

    ad = ad_import
    np = np_import
    pd = pd_import
    sc = sc_import
    sp = sp_import
    tifffile = tifffile_import
    normalize = normalize_import
    ConvexHull = ConvexHull_import
    polygon = polygon_import
    binary_closing = binary_closing_import
    disk = disk_import
    remove_small_holes = remove_small_holes_import
    remove_small_objects = remove_small_objects_import
    find_boundaries = find_boundaries_import
    StarDist2D = StarDist2D_import


def get_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def get_pandas():
    try:
        return pd
    except NameError:
        import pandas as pd_import

        return pd_import


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run StarDist segmentation parameter sweep for Visium HD 2um bins "
            "and write summary CSVs."
        )
    )
    parser.add_argument("--base-dir", type=Path, default=Path(DEFAULT_BASE_DIR))
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument(
        "--gpu",
        default="1",
        help="CUDA_VISIBLE_DEVICES value. Use 'cpu' or '-1' to force CPU.",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU list for coordinator mode, e.g. 0,1,2,3.",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model-basedir", type=Path, default=Path(DEFAULT_MODEL_BASEDIR))
    parser.add_argument("--prob-list", type=float, nargs="+", default=DEFAULT_PROB_LIST)
    parser.add_argument("--nms-list", type=float, nargs="+", default=DEFAULT_NMS_LIST)
    parser.add_argument("--default-prob", type=float, default=DEFAULT_PROB_THRESH)
    parser.add_argument("--default-nms", type=float, default=DEFAULT_NMS_THRESH)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-params", type=int, default=None)
    parser.add_argument("--qc-patch-size", type=int, default=2000)
    parser.add_argument("--n-qc-patches", type=int, default=3)
    parser.add_argument(
        "--worker-id",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--create-done-markers",
        action="store_true",
        help="Create DONE markers for existing valid h5ad/tif outputs before running.",
    )
    return parser.parse_args()


def setup_logger(log_dir: Path, log_suffix: str = "") -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"{LOGGER_NAME}{log_suffix}")
    logger.setLevel(logging.INFO)
    logger.handlers = []

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    log_file = log_dir / (
        f"visium_hd_stardist_crop{log_suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.info(f"Log file: {log_file}")
    return logger


def configure_tensorflow(logger: logging.Logger) -> None:
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            logger.warning(f"Could not set memory growth for {gpu}: {e}")

    logger.info(f"GPUs: {tf.config.list_physical_devices('GPU')}")


def format_float_for_path(x: float) -> str:
    return str(x).replace(".", "p")


def build_prob_nms_sweep_params(
    prob_list: list[float],
    nms_list: list[float],
    default_prob: float,
    default_nms: float,
) -> list[dict[str, float | str]]:
    params = []

    for p in prob_list:
        params.append(
            {
                "prob_thresh": float(p),
                "nms_thresh": float(default_nms),
            }
        )

    for n in nms_list:
        params.append(
            {
                "prob_thresh": float(default_prob),
                "nms_thresh": float(n),
            }
        )

    seen = set()
    unique_params = []

    for d in params:
        key = (d["prob_thresh"], d["nms_thresh"])
        if key in seen:
            continue

        seen.add(key)
        d["param_tag"] = (
            f"prob{format_float_for_path(d['prob_thresh'])}"
            f"_nms{format_float_for_path(d['nms_thresh'])}"
        )
        unique_params.append(d)

    return unique_params


def get_sample_dirs(base_dir: Path) -> list[Path]:
    return sorted([p for p in Path(base_dir).iterdir() if p.is_dir()])


def find_unique_tif(sample_dir: Path) -> Path:
    sample_dir = Path(sample_dir)

    tif_files = (
        list(sample_dir.glob("*.tif"))
        + list(sample_dir.glob("*.tiff"))
        + list(sample_dir.glob("*.TIF"))
        + list(sample_dir.glob("*.TIFF"))
    )

    if len(tif_files) != 1:
        raise ValueError(
            f"Expected exactly one .tif/.tiff file in {sample_dir}, "
            f"but found {len(tif_files)}: {tif_files}"
        )

    return tif_files[0]


def ensure_rgb(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)

    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)

    if img.ndim == 3 and img.shape[-1] == 4:
        return img[..., :3]

    if img.ndim == 3 and img.shape[-1] == 3:
        return img

    raise ValueError(f"Unsupported image shape: {img.shape}")


def get_tif_shape(tif_path: Path) -> tuple[int, ...]:
    with tifffile.TiffFile(tif_path) as tif:
        shape = tif.pages[0].shape
    return shape


def read_tif_crop(tif_path: Path, bbox: tuple[int, int, int, int], logger: logging.Logger | None = None) -> np.ndarray:
    x0, y0, x1, y1 = bbox

    try:
        if logger is not None:
            logger.info("Trying tifffile.memmap for crop reading.")

        arr = tifffile.memmap(tif_path)
        crop = np.asarray(arr[y0:y1, x0:x1])
        crop = ensure_rgb(crop)

        if logger is not None:
            logger.info(f"Read crop by memmap: shape={crop.shape}, dtype={crop.dtype}")

        return crop

    except Exception as e:
        if logger is not None:
            logger.warning(
                f"tifffile.memmap failed: {repr(e)}. "
                f"Falling back to tifffile.imread full image, then crop."
            )

        img = tifffile.imread(tif_path)
        crop = img[y0:y1, x0:x1]
        crop = ensure_rgb(crop)

        del img
        gc.collect()

        if logger is not None:
            logger.info(f"Read crop by full imread fallback: shape={crop.shape}, dtype={crop.dtype}")

        return crop


def read_visium_hd_2um(sample_dir: Path, logger: logging.Logger | None = None) -> tuple[ad.AnnData, dict]:
    sample_dir = Path(sample_dir)

    bin_dir = sample_dir / "outs" / "binned_outputs" / "square_002um"
    h5_path = bin_dir / "filtered_feature_bc_matrix.h5"
    spatial_dir = bin_dir / "spatial"
    scalefactors_path = spatial_dir / "scalefactors_json.json"

    if not h5_path.exists():
        raise FileNotFoundError(f"Missing matrix file: {h5_path}")

    if not spatial_dir.exists():
        raise FileNotFoundError(f"Missing spatial directory: {spatial_dir}")

    if logger is not None:
        logger.info(f"Reading 2um matrix: {h5_path}")

    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()

    if not sp.issparse(adata.X):
        adata.X = sp.csr_matrix(adata.X)
    else:
        adata.X = adata.X.tocsr()

    parquet_path = spatial_dir / "tissue_positions.parquet"
    csv_path = spatial_dir / "tissue_positions_list.csv"

    if parquet_path.exists():
        pos = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        pos = pd.read_csv(csv_path, header=None)

        if pos.shape[1] >= 6:
            pos.columns = [
                "barcode",
                "in_tissue",
                "array_row",
                "array_col",
                "pxl_row_in_fullres",
                "pxl_col_in_fullres",
            ]
        else:
            raise ValueError(f"Unexpected tissue_positions_list.csv shape: {pos.shape}")
    else:
        raise FileNotFoundError(
            f"No tissue_positions.parquet or tissue_positions_list.csv in {spatial_dir}"
        )

    pos = pos.rename(
        columns={
            "pxl_col_in_fullres": "x_fullres",
            "pxl_row_in_fullres": "y_fullres",
        }
    )

    required = {"barcode", "x_fullres", "y_fullres"}
    missing = required - set(pos.columns)

    if missing:
        raise ValueError(
            f"Missing required spatial columns: {missing}. "
            f"Available columns: {pos.columns.tolist()}"
        )

    pos = pos.set_index("barcode")
    common = adata.obs_names.intersection(pos.index)

    if len(common) == 0:
        raise ValueError("No overlap between matrix barcodes and spatial position barcodes.")

    if len(common) < adata.n_obs and logger is not None:
        logger.warning(f"Only {len(common)}/{adata.n_obs} matrix barcodes have spatial coordinates.")

    adata = adata[common].copy()
    pos = pos.loc[adata.obs_names]

    adata.obsm["spatial"] = pos[["x_fullres", "y_fullres"]].to_numpy(dtype=np.float64)

    for col in pos.columns:
        if col not in ["x_fullres", "y_fullres"]:
            adata.obs[col] = pos[col].values

    if scalefactors_path.exists():
        with open(scalefactors_path) as f:
            scalefactors = json.load(f)
    else:
        scalefactors = {}
        if logger is not None:
            logger.warning(f"Missing scalefactors_json.json: {scalefactors_path}")

    adata.uns["spatial_scalefactors"] = scalefactors
    return adata, scalefactors


def compute_capture_bbox_from_bins(
    coords_full: np.ndarray,
    image_shape: tuple[int, ...],
    scalefactors: dict | None = None,
    padding_px: int | None = None,
) -> tuple[int, int, int, int]:
    h, w = image_shape[:2]

    coords = np.asarray(coords_full)
    x = coords[:, 0]
    y = coords[:, 1]

    if padding_px is None:
        if scalefactors is not None and "spot_diameter_fullres" in scalefactors:
            padding_px = int(np.ceil(float(scalefactors["spot_diameter_fullres"]) * 4))
        else:
            padding_px = 128

    x0 = max(0, int(np.floor(x.min() - padding_px)))
    x1 = min(w, int(np.ceil(x.max() + padding_px)))
    y0 = max(0, int(np.floor(y.min() - padding_px)))
    y1 = min(h, int(np.ceil(y.max() + padding_px)))

    return x0, y0, x1, y1


def make_segmentation_region_mask_from_bins_crop(
    coords_full: np.ndarray,
    crop_shape: tuple[int, ...],
    bbox: tuple[int, int, int, int],
    scalefactors: dict | None = None,
    padding_px: int | None = None,
    downsample: int = 4,
    closing_radius: int = 5,
    min_size: int = 1000,
    hole_size: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bbox
    h_crop, w_crop = crop_shape[:2]

    coords = np.asarray(coords_full).copy()
    coords[:, 0] -= x0
    coords[:, 1] -= y0

    x = coords[:, 0]
    y = coords[:, 1]

    if padding_px is None:
        if scalefactors is not None and "spot_diameter_fullres" in scalefactors:
            padding_px = int(np.ceil(float(scalefactors["spot_diameter_fullres"]) * 4))
        else:
            padding_px = 128

    h_small = int(np.ceil(h_crop / downsample))
    w_small = int(np.ceil(w_crop / downsample))
    mask_small = np.zeros((h_small, w_small), dtype=bool)

    pts = np.column_stack([x, y])
    hull = ConvexHull(pts)
    hull_pts = pts[hull.vertices]

    cx = hull_pts[:, 0].mean()
    cy = hull_pts[:, 1].mean()

    vec = hull_pts - np.array([cx, cy])
    norm = np.linalg.norm(vec, axis=1)
    norm[norm == 0] = 1

    hull_padded = hull_pts + vec / norm[:, None] * padding_px

    xs = np.clip(hull_padded[:, 0] / downsample, 0, w_small - 1)
    ys = np.clip(hull_padded[:, 1] / downsample, 0, h_small - 1)

    rr, cc = polygon(ys, xs, shape=mask_small.shape)
    mask_small[rr, cc] = True

    if closing_radius is not None and closing_radius > 0:
        mask_small = binary_closing(mask_small, disk(closing_radius))

    mask_small = remove_small_objects(mask_small, min_size=min_size)
    mask_small = remove_small_holes(mask_small, area_threshold=hole_size)

    region_mask_crop = np.repeat(
        np.repeat(mask_small, downsample, axis=0),
        downsample,
        axis=1,
    )
    region_mask_crop = region_mask_crop[:h_crop, :w_crop].astype(bool)

    return region_mask_crop, mask_small


def mask_outside_region_to_white_crop(img_crop_rgb: np.ndarray, region_mask_crop: np.ndarray) -> np.ndarray:
    img_masked = img_crop_rgb.copy()

    if img_masked.dtype == np.uint8:
        white = 255
    else:
        white = 1.0

    img_masked[~region_mask_crop] = white
    return img_masked


def run_stardist_big_on_crop_region(
    img_crop_rgb: np.ndarray,
    region_mask_crop: np.ndarray,
    model: StarDist2D,
    prob_thresh: float = 0.01,
    nms_thresh: float = 0.3,
    normalize_pmin: float = 1,
    normalize_pmax: float = 99.8,
    block_size: int = 2048,
    context: int = 256,
    min_overlap: int = 256,
    n_tiles: tuple[int, int, int] = (2, 2, 1),
    dtype=None,
    logger: logging.Logger | None = None,
):
    if dtype is None:
        dtype = np.uint32

    if logger is not None:
        logger.info(
            f"StarDist crop input shape={img_crop_rgb.shape}, "
            f"region_fraction={region_mask_crop.mean():.4f}, "
            f"block_size={block_size}, context={context}, "
            f"min_overlap={min_overlap}, n_tiles={n_tiles}"
        )

    img_masked = mask_outside_region_to_white_crop(img_crop_rgb, region_mask_crop)
    img_norm = normalize(img_masked, normalize_pmin, normalize_pmax, axis=(0, 1)).astype(np.float32)

    del img_masked
    gc.collect()

    labels_crop, polys = model.predict_instances_big(
        img_norm,
        axes="YXC",
        block_size=block_size,
        prob_thresh=prob_thresh,
        nms_thresh=nms_thresh,
        min_overlap=min_overlap,
        context=context,
        normalizer=None,
        n_tiles=n_tiles,
    )

    labels_crop = labels_crop.astype(dtype)
    labels_crop[~region_mask_crop] = 0

    del img_norm
    gc.collect()

    return labels_crop, polys


def filter_labels_by_region_overlap(
    labels: np.ndarray,
    region_mask: np.ndarray,
    min_overlap_fraction: float = 0.5,
    min_area: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    region_mask = np.asarray(region_mask).astype(bool)

    max_label = int(labels.max())

    object_area = np.bincount(labels.ravel(), minlength=max_label + 1)
    region_area = np.bincount(labels[region_mask].ravel(), minlength=max_label + 1)
    overlap_fraction = region_area / np.maximum(object_area, 1)

    keep = (overlap_fraction >= min_overlap_fraction) & (object_area >= min_area)
    keep[0] = False

    labels_filtered = labels.copy()
    labels_filtered[~keep[labels_filtered]] = 0

    return labels_filtered, keep, overlap_fraction, object_area


def safe_write_label_tif(path: Path, labels: np.ndarray, logger: logging.Logger | None = None) -> None:
    path = Path(path)

    try:
        tifffile.imwrite(path, labels.astype(np.uint32), compression="zlib")
        if logger is not None:
            logger.info(f"Saved compressed label tif: {path}")

    except Exception as e:
        if logger is not None:
            logger.warning(
                f"Failed to save compressed tif due to: {repr(e)}. "
                f"Falling back to uncompressed tif."
            )

        tifffile.imwrite(path, labels.astype(np.uint32))

        if logger is not None:
            logger.info(f"Saved uncompressed label tif: {path}")


def assign_bins_to_labels_crop(
    adata: ad.AnnData,
    labels_crop: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bbox
    coords = adata.obsm["spatial"]

    x_crop = np.round(coords[:, 0] - x0).astype(np.int64)
    y_crop = np.round(coords[:, 1] - y0).astype(np.int64)

    h_crop, w_crop = labels_crop.shape

    valid = (
        (x_crop >= 0)
        & (x_crop < w_crop)
        & (y_crop >= 0)
        & (y_crop < h_crop)
    )

    bin_labels = np.zeros(adata.n_obs, dtype=np.uint32)
    bin_labels[valid] = labels_crop[y_crop[valid], x_crop[valid]]

    adata.obs["stardist_label"] = bin_labels
    return bin_labels, valid


def aggregate_bins_to_cells(
    adata: ad.AnnData,
    label_key: str = "stardist_label",
    min_bins_per_cell: int = 1,
) -> ad.AnnData:
    labels = adata.obs[label_key].to_numpy().astype(np.uint32)
    valid = labels > 0

    if valid.sum() == 0:
        raise ValueError("No bins assigned to segmented cells.")

    labels_valid = labels[valid]
    unique_labels, inverse = np.unique(labels_valid, return_inverse=True)

    n_cells = len(unique_labels)
    n_bins_valid = valid.sum()

    rows = inverse
    cols = np.arange(n_bins_valid)
    data = np.ones(n_bins_valid, dtype=np.float32)

    matrix = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_bins_valid))
    x_bins = adata.X[valid]

    if not sp.issparse(x_bins):
        x_bins = sp.csr_matrix(x_bins)
    else:
        x_bins = x_bins.tocsr()

    x_cells = matrix @ x_bins
    x_cells = x_cells.tocsr()

    n_bins_per_cell = np.asarray(matrix.sum(axis=1)).ravel().astype(int)
    keep = n_bins_per_cell >= min_bins_per_cell

    x_cells = x_cells[keep]
    unique_labels = unique_labels[keep]
    n_bins_per_cell = n_bins_per_cell[keep]

    cell_ids = np.array([f"cell_{x}" for x in unique_labels], dtype=object)

    obs = pd.DataFrame(
        {
            "stardist_label": unique_labels,
            "n_bins": n_bins_per_cell,
        },
        index=cell_ids,
    )

    adata_cell = ad.AnnData(X=x_cells, obs=obs, var=adata.var.copy())

    coords_valid = adata.obsm["spatial"][valid]
    matrix_kept = matrix[keep]

    x_sum = np.asarray(matrix_kept @ coords_valid[:, 0]).ravel()
    y_sum = np.asarray(matrix_kept @ coords_valid[:, 1]).ravel()

    x_centroid = x_sum / n_bins_per_cell
    y_centroid = y_sum / n_bins_per_cell
    adata_cell.obsm["spatial"] = np.column_stack([x_centroid, y_centroid])

    total_counts = np.asarray(x_cells.sum(axis=1)).ravel()
    n_genes_by_counts = np.asarray((x_cells > 0).sum(axis=1)).ravel()

    adata_cell.obs["total_counts"] = total_counts
    adata_cell.obs["n_genes_by_counts"] = n_genes_by_counts

    return adata_cell


def summarize_vector(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x)

    if x.size == 0:
        return {
            "min": np.nan,
            "max": np.nan,
            "median": np.nan,
            "mean": np.nan,
        }

    return {
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "median": float(np.median(x)),
        "mean": float(np.mean(x)),
    }


def summarize_adata_cell(adata_cell: ad.AnnData) -> dict[str, float | int]:
    n_bins_stats = summarize_vector(adata_cell.obs["n_bins"].to_numpy())
    total_counts_stats = summarize_vector(adata_cell.obs["total_counts"].to_numpy())

    return {
        "n_cells": int(adata_cell.n_obs),
        "n_genes": int(adata_cell.n_vars),
        "n_bins_min": n_bins_stats["min"],
        "n_bins_max": n_bins_stats["max"],
        "n_bins_median": n_bins_stats["median"],
        "n_bins_mean": n_bins_stats["mean"],
        "total_counts_min": total_counts_stats["min"],
        "total_counts_max": total_counts_stats["max"],
        "total_counts_median": total_counts_stats["median"],
        "total_counts_mean": total_counts_stats["mean"],
    }


def make_h5ad_safe(obj):
    if isinstance(obj, dict):
        return {str(k): make_h5ad_safe(v) for k, v in obj.items()}

    if isinstance(obj, tuple):
        return [make_h5ad_safe(x) for x in obj]

    if isinstance(obj, list):
        return [make_h5ad_safe(x) for x in obj]

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    return obj


def save_region_mask_qc_crop(
    img_crop_rgb: np.ndarray,
    region_mask_crop: np.ndarray,
    adata: ad.AnnData,
    bbox: tuple[int, int, int, int],
    out_png: Path,
    downsample: int = 8,
    point_size: float = 0.1,
) -> None:
    plt = get_pyplot()
    x0, y0, x1, y1 = bbox

    coords = adata.obsm["spatial"]
    x = (coords[:, 0] - x0) / downsample
    y = (coords[:, 1] - y0) / downsample

    img_small = img_crop_rgb[::downsample, ::downsample]
    mask_small = region_mask_crop[::downsample, ::downsample]

    img_show = img_small.astype(np.float32)
    if img_show.max() > 1.5:
        img_show = img_show / 255.0

    overlay = img_show.copy()
    overlay[mask_small] = 0.65 * overlay[mask_small] + 0.35 * np.array([1.0, 0.0, 0.0])

    plt.figure(figsize=(10, 10))
    plt.imshow(overlay)
    plt.scatter(x, y, s=point_size, c="cyan", alpha=0.25, linewidths=0)
    plt.axis("off")
    plt.title(f"Segmentation region from 2um bins\ncrop bbox fullres={bbox}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def sample_random_region_patches(
    region_mask: np.ndarray,
    patch_size: int = 2000,
    n_patches: int = 3,
    min_region_fraction: float = 0.3,
    seed: int = 0,
    max_tries: int = 500,
) -> list[dict[str, float | int]]:
    rng = np.random.default_rng(seed)

    h, w = region_mask.shape
    patches = []
    tries = 0

    while len(patches) < n_patches and tries < max_tries:
        tries += 1

        x0 = int(rng.integers(0, max(1, w - patch_size)))
        y0 = int(rng.integers(0, max(1, h - patch_size)))

        patch_mask = region_mask[y0 : y0 + patch_size, x0 : x0 + patch_size]
        frac = float(patch_mask.mean())

        if frac >= min_region_fraction:
            patches.append(
                {
                    "x0": x0,
                    "y0": y0,
                    "x1": x0 + patch_size,
                    "y1": y0 + patch_size,
                    "region_fraction": frac,
                }
            )

    if len(patches) < n_patches:
        ys, xs = np.where(region_mask)
        if len(xs) == 0:
            raise ValueError("region_mask is empty.")

        x_center = int(np.median(xs))
        y_center = int(np.median(ys))

        x0 = max(0, min(w - patch_size, x_center - patch_size // 2))
        y0 = max(0, min(h - patch_size, y_center - patch_size // 2))

        patches.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": x0 + patch_size,
                "y1": y0 + patch_size,
                "region_fraction": float(region_mask[y0 : y0 + patch_size, x0 : x0 + patch_size].mean()),
            }
        )

    return patches[:n_patches]


def save_segmentation_qc_patch_crop(
    img_crop_rgb: np.ndarray,
    region_mask_crop: np.ndarray,
    labels_crop: np.ndarray,
    out_png: Path,
    x0: int,
    y0: int,
    patch_size: int = 2000,
    bbox: tuple[int, int, int, int] | None = None,
) -> None:
    plt = get_pyplot()
    h, w = labels_crop.shape

    x0 = int(x0)
    y0 = int(y0)

    x1 = min(x0 + patch_size, w)
    y1 = min(y0 + patch_size, h)

    img_patch = img_crop_rgb[y0:y1, x0:x1]
    mask_patch = region_mask_crop[y0:y1, x0:x1]
    labels_patch = labels_crop[y0:y1, x0:x1]

    boundaries = find_boundaries(labels_patch, mode="outer")

    img_show = img_patch.astype(np.float32)
    if img_show.max() > 1.5:
        img_show = img_show / 255.0

    boundary_overlay = img_show.copy()
    boundary_overlay[boundaries, 0] = 1.0
    boundary_overlay[boundaries, 1] = 0.0
    boundary_overlay[boundaries, 2] = 0.0

    n_obj = len(np.unique(labels_patch)) - int(0 in labels_patch)

    title = f"crop x={x0}:{x1}, y={y0}:{y1}"
    if bbox is not None:
        full_x0 = x0 + bbox[0]
        full_x1 = x1 + bbox[0]
        full_y0 = y0 + bbox[1]
        full_y1 = y1 + bbox[1]
        title += f"\nfullres x={full_x0}:{full_x1}, y={full_y0}:{full_y1}"

    plt.figure(figsize=(18, 6))

    plt.subplot(1, 3, 1)
    plt.imshow(img_patch)
    plt.axis("off")
    plt.title("Original image crop")

    plt.subplot(1, 3, 2)
    plt.imshow(mask_patch, cmap="gray")
    plt.axis("off")
    plt.title("Segmentation region mask")

    plt.subplot(1, 3, 3)
    plt.imshow(boundary_overlay)
    plt.axis("off")
    plt.title(f"Boundary overlay, n={n_obj}")

    plt.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def save_three_random_segmentation_qc_crop(
    img_crop_rgb: np.ndarray,
    region_mask_crop: np.ndarray,
    labels_crop: np.ndarray,
    out_dir: Path,
    sample_name: str,
    param_tag: str,
    bbox: tuple[int, int, int, int],
    patch_size: int = 2000,
    n_patches: int = 3,
    seed: int = 0,
    logger: logging.Logger | None = None,
) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patches = sample_random_region_patches(
        region_mask=region_mask_crop,
        patch_size=patch_size,
        n_patches=n_patches,
        min_region_fraction=0.3,
        seed=seed,
    )

    qc_paths = []

    for i, patch in enumerate(patches, start=1):
        out_png = out_dir / f"{sample_name}__{param_tag}__segmentation_qc_patch{i}.png"

        save_segmentation_qc_patch_crop(
            img_crop_rgb=img_crop_rgb,
            region_mask_crop=region_mask_crop,
            labels_crop=labels_crop,
            out_png=out_png,
            x0=patch["x0"],
            y0=patch["y0"],
            patch_size=patch_size,
            bbox=bbox,
        )

        qc_paths.append(str(out_png))

        if logger is not None:
            logger.info(
                f"{sample_name} | {param_tag} | saved QC patch {i}: "
                f"{out_png} | crop_x={patch['x0']} crop_y={patch['y0']} "
                f"region_fraction={patch['region_fraction']:.3f}"
            )

    return qc_paths


def get_job_paths(sample_dir: Path, sweep_param: dict, out_dir: Path) -> tuple[Path, Path, Path, Path]:
    sample_name = Path(sample_dir).name
    param_tag = sweep_param["param_tag"]

    sample_out_dir = Path(out_dir) / param_tag / sample_name

    out_h5ad = sample_out_dir / f"{sample_name}__{param_tag}__stardist_cell_2um_aggregated.h5ad"
    label_tif = sample_out_dir / f"{sample_name}__{param_tag}__stardist_labels_crop.tif"
    done_marker = sample_out_dir / f"{sample_name}__{param_tag}__DONE.txt"

    return sample_out_dir, out_h5ad, label_tif, done_marker


def is_job_completed(
    sample_dir: Path,
    sweep_param: dict,
    out_dir: Path,
    logger: logging.Logger | None = None,
) -> bool:
    sample_out_dir, out_h5ad, label_tif, done_marker = get_job_paths(
        sample_dir,
        sweep_param,
        out_dir=out_dir,
    )

    if not done_marker.exists():
        return False

    if not out_h5ad.exists():
        return False

    if not label_tif.exists():
        return False

    try:
        adata_tmp = sc.read_h5ad(out_h5ad, backed="r")
        n_obs = adata_tmp.n_obs
        n_vars = adata_tmp.n_vars
        adata_tmp.file.close()

        if n_obs == 0 or n_vars == 0:
            return False

    except Exception as e:
        if logger is not None:
            logger.warning(
                f"Existing h5ad appears corrupted or unreadable: {out_h5ad}. "
                f"Will rerun. Error: {repr(e)}"
            )
        return False

    return True


def process_one_sample_one_param_crop(
    sample_dir: Path,
    sample_index: int,
    n_samples: int,
    param_index: int,
    n_params: int,
    sweep_param: dict,
    model: StarDist2D,
    out_dir: Path,
    fixed_params: dict,
    qc_patch_size: int = 2000,
    n_qc_patches: int = 3,
    logger: logging.Logger | None = None,
) -> dict:
    sample_dir = Path(sample_dir)
    sample_name = sample_dir.name

    prob_thresh = sweep_param["prob_thresh"]
    nms_thresh = sweep_param["nms_thresh"]
    param_tag = sweep_param["param_tag"]

    if logger is None:
        logger = logging.getLogger(LOGGER_NAME)

    sample_out_dir, out_h5ad, label_tif, done_marker = get_job_paths(
        sample_dir,
        sweep_param,
        out_dir=out_dir,
    )

    sample_qc_dir = sample_out_dir / "qc"
    sample_out_dir.mkdir(parents=True, exist_ok=True)
    sample_qc_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 120)
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | param={param_tag} | START"
    )

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 1/9 read 2um Visium HD"
    )
    adata_2um, scalefactors = read_visium_hd_2um(sample_dir, logger=logger)
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | 2um adata shape={adata_2um.shape}"
    )

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 2/9 get TIFF shape"
    )
    tif_path = find_unique_tif(sample_dir)
    image_shape = get_tif_shape(tif_path)
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | tif={tif_path.name}, full TIFF shape={image_shape}"
    )

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 3/9 compute capture bbox"
    )
    bbox = compute_capture_bbox_from_bins(
        coords_full=adata_2um.obsm["spatial"],
        image_shape=image_shape,
        scalefactors=scalefactors,
        padding_px=None,
    )
    crop_h = bbox[3] - bbox[1]
    crop_w = bbox[2] - bbox[0]
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | bbox_fullres={bbox}, crop_size=(H={crop_h}, W={crop_w})"
    )

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 4/9 read TIFF crop"
    )
    img_crop_rgb = read_tif_crop(tif_path=tif_path, bbox=bbox, logger=logger)

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 5/9 build crop-level segmentation region"
    )
    region_mask_crop, region_mask_small = make_segmentation_region_mask_from_bins_crop(
        coords_full=adata_2um.obsm["spatial"],
        crop_shape=img_crop_rgb.shape,
        bbox=bbox,
        scalefactors=scalefactors,
        padding_px=None,
        downsample=4,
        closing_radius=5,
        min_size=1000,
        hole_size=1000,
    )
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | crop_region_fraction={region_mask_crop.mean():.4f}"
    )

    region_qc_png = sample_qc_dir / f"{sample_name}__{param_tag}__region_mask_qc_crop.png"
    save_region_mask_qc_crop(
        img_crop_rgb=img_crop_rgb,
        region_mask_crop=region_mask_crop,
        adata=adata_2um,
        bbox=bbox,
        out_png=region_qc_png,
        downsample=8,
    )
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | saved region QC: {region_qc_png}"
    )

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 6/9 StarDist segmentation on crop | "
        f"prob_thresh={prob_thresh}, nms_thresh={nms_thresh}"
    )
    labels_crop_raw, polys = run_stardist_big_on_crop_region(
        img_crop_rgb=img_crop_rgb,
        region_mask_crop=region_mask_crop,
        model=model,
        prob_thresh=prob_thresh,
        nms_thresh=nms_thresh,
        normalize_pmin=fixed_params["normalize_pmin"],
        normalize_pmax=fixed_params["normalize_pmax"],
        block_size=fixed_params["block_size"],
        context=fixed_params["context"],
        min_overlap=fixed_params["min_overlap"],
        n_tiles=fixed_params["n_tiles"],
        dtype=np.uint32,
        logger=logger,
    )

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 7/9 filter labels"
    )
    labels_crop, keep, overlap_fraction, object_area = filter_labels_by_region_overlap(
        labels_crop_raw,
        region_mask_crop,
        min_overlap_fraction=0.5,
        min_area=5,
    )

    del labels_crop_raw
    gc.collect()

    n_segmented_objects = int(keep.sum())
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | n_segmented_objects={n_segmented_objects}"
    )
    safe_write_label_tif(label_tif, labels_crop, logger=logger)

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 8/9 save random segmentation QC patches"
    )
    qc_paths = save_three_random_segmentation_qc_crop(
        img_crop_rgb=img_crop_rgb,
        region_mask_crop=region_mask_crop,
        labels_crop=labels_crop,
        out_dir=sample_qc_dir,
        sample_name=sample_name,
        param_tag=param_tag,
        bbox=bbox,
        patch_size=qc_patch_size,
        n_patches=n_qc_patches,
        seed=sample_index * 1000 + param_index,
        logger=logger,
    )

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | Step 9/9 assign bins and aggregate to h5ad"
    )
    bin_labels, valid = assign_bins_to_labels_crop(adata_2um, labels_crop, bbox=bbox)
    n_assigned_bins = int((bin_labels > 0).sum())
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | n_assigned_bins={n_assigned_bins}/{adata_2um.n_obs}"
    )

    adata_cell = aggregate_bins_to_cells(adata_2um, label_key="stardist_label", min_bins_per_cell=1)

    if not sp.issparse(adata_cell.X):
        adata_cell.X = sp.csr_matrix(adata_cell.X)
    else:
        adata_cell.X = adata_cell.X.tocsr()

    cell_summary = summarize_adata_cell(adata_cell)
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | n_cells={cell_summary['n_cells']}"
    )
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | "
        f"n_bins_per_cell: "
        f"min={cell_summary['n_bins_min']:.0f}, "
        f"max={cell_summary['n_bins_max']:.0f}, "
        f"median={cell_summary['n_bins_median']:.2f}, "
        f"mean={cell_summary['n_bins_mean']:.2f}"
    )
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | "
        f"total_counts_per_cell: "
        f"min={cell_summary['total_counts_min']:.2f}, "
        f"max={cell_summary['total_counts_max']:.2f}, "
        f"median={cell_summary['total_counts_median']:.2f}, "
        f"mean={cell_summary['total_counts_mean']:.2f}"
    )

    adata_cell.uns["sample"] = sample_name
    adata_cell.uns["source_sample_dir"] = str(sample_dir)
    adata_cell.uns["source_tif"] = str(tif_path)
    adata_cell.uns["parameter_tag"] = param_tag
    adata_cell.uns["stardist_params"] = {
        "prob_thresh": float(prob_thresh),
        "nms_thresh": float(nms_thresh),
        "normalize_pmin": float(fixed_params["normalize_pmin"]),
        "normalize_pmax": float(fixed_params["normalize_pmax"]),
        "block_size": int(fixed_params["block_size"]),
        "context": int(fixed_params["context"]),
        "min_overlap": int(fixed_params["min_overlap"]),
        "n_tiles": list(fixed_params["n_tiles"]),
    }
    adata_cell.uns["label_tif_is_crop"] = True
    adata_cell.uns["label_tif_path"] = str(label_tif)
    adata_cell.uns["crop_bbox_fullres"] = {
        "x0": int(bbox[0]),
        "y0": int(bbox[1]),
        "x1": int(bbox[2]),
        "y1": int(bbox[3]),
    }
    adata_cell.uns["n_segmented_objects"] = int(n_segmented_objects)
    adata_cell.uns["n_assigned_bins"] = int(n_assigned_bins)
    adata_cell.uns.update(cell_summary)
    adata_cell.uns = make_h5ad_safe(dict(adata_cell.uns))

    adata_cell.write_h5ad(out_h5ad, compression="gzip")
    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | {param_tag} | saved h5ad: {out_h5ad}"
    )

    with open(done_marker, "w") as f:
        f.write(f"sample={sample_name}\n")
        f.write(f"param_tag={param_tag}\n")
        f.write(f"prob_thresh={prob_thresh}\n")
        f.write(f"nms_thresh={nms_thresh}\n")
        f.write(f"n_cells={cell_summary['n_cells']}\n")
        f.write(f"n_assigned_bins={n_assigned_bins}\n")
        f.write(f"n_segmented_objects={n_segmented_objects}\n")
        f.write(f"crop_bbox_fullres={bbox}\n")
        f.write(f"finished_at={datetime.now().isoformat()}\n")

    logger.info(
        f"[sample {sample_index}/{n_samples}] "
        f"[param {param_index}/{n_params}] "
        f"sample={sample_name} | param={param_tag} | DONE"
    )

    result = {
        "sample": sample_name,
        "param_tag": param_tag,
        "prob_thresh": prob_thresh,
        "nms_thresh": nms_thresh,
        "status": "success",
        "n_segmented_objects": int(n_segmented_objects),
        "n_assigned_bins": int(n_assigned_bins),
        "n_total_bins": int(adata_2um.n_obs),
        **cell_summary,
        "crop_x0": int(bbox[0]),
        "crop_y0": int(bbox[1]),
        "crop_x1": int(bbox[2]),
        "crop_y1": int(bbox[3]),
        "crop_h": int(crop_h),
        "crop_w": int(crop_w),
        "out_h5ad": str(out_h5ad),
        "label_tif": str(label_tif),
        "done_marker": str(done_marker),
        "region_qc_png": str(region_qc_png),
        "qc_patch_1": qc_paths[0] if len(qc_paths) > 0 else None,
        "qc_patch_2": qc_paths[1] if len(qc_paths) > 1 else None,
        "qc_patch_3": qc_paths[2] if len(qc_paths) > 2 else None,
    }

    del img_crop_rgb
    del region_mask_crop
    del labels_crop
    del adata_2um
    del adata_cell
    gc.collect()

    return result


def create_done_markers_for_existing_outputs(
    sample_dirs: list[Path],
    sweep_params: list[dict],
    out_dir: Path,
    logger: logging.Logger | None = None,
) -> int:
    n_created = 0

    for sweep_param in sweep_params:
        for sample_dir in sample_dirs:
            sample_name = Path(sample_dir).name
            sample_out_dir, out_h5ad, label_tif, done_marker = get_job_paths(
                sample_dir,
                sweep_param,
                out_dir=out_dir,
            )

            if done_marker.exists():
                continue

            if not out_h5ad.exists() or not label_tif.exists():
                continue

            try:
                adata_tmp = sc.read_h5ad(out_h5ad, backed="r")
                n_obs = adata_tmp.n_obs
                n_vars = adata_tmp.n_vars
                adata_tmp.file.close()

                if n_obs == 0 or n_vars == 0:
                    continue

                with open(done_marker, "w") as f:
                    f.write(f"sample={sample_name}\n")
                    f.write(f"param_tag={sweep_param['param_tag']}\n")
                    f.write(f"prob_thresh={sweep_param['prob_thresh']}\n")
                    f.write(f"nms_thresh={sweep_param['nms_thresh']}\n")
                    f.write(f"n_cells={n_obs}\n")
                    f.write(f"n_genes={n_vars}\n")
                    f.write("created_retroactively=True\n")
                    f.write(f"created_at={datetime.now().isoformat()}\n")

                n_created += 1

                if logger is not None:
                    logger.info(f"Created DONE marker: {done_marker}")

            except Exception as e:
                if logger is not None:
                    logger.warning(f"Could not validate existing output: {out_h5ad}, error={repr(e)}")

    if logger is not None:
        logger.info(f"Created {n_created} DONE markers.")

    return n_created


def find_model_location(model_name: str, model_basedir: Path) -> tuple[str, Path]:
    model_basedir = Path(model_basedir)

    direct_files = [
        model_basedir / "config.json",
        model_basedir / "thresholds.json",
        model_basedir / "weights_best.h5",
    ]
    if all(p.exists() for p in direct_files):
        return model_basedir.name, model_basedir.parent

    nested_dir = model_basedir / model_name
    nested_files = [
        nested_dir / "config.json",
        nested_dir / "thresholds.json",
        nested_dir / "weights_best.h5",
    ]
    if all(p.exists() for p in nested_files):
        return model_name, model_basedir

    raise FileNotFoundError(
        "Could not find local StarDist model files. Expected either "
        f"{model_basedir}/config.json + thresholds.json + weights_best.h5, "
        f"or {nested_dir}/config.json + thresholds.json + weights_best.h5. "
        "Run StarDist2D.from_pretrained('2D_versatile_he') once, copy the model "
        "to a persistent directory, or pass the correct --model-basedir."
    )


def load_stardist_model(model_name: str, model_basedir: Path, logger: logging.Logger) -> StarDist2D:
    load_name, load_basedir = find_model_location(model_name, model_basedir)
    logger.info(f"Loading StarDist model name={load_name}, basedir={load_basedir}")
    return StarDist2D(config=None, name=load_name, basedir=str(load_basedir))


def run_parameter_sweep(
    sample_dirs: list[Path],
    sweep_params: list[dict],
    model: StarDist2D,
    out_dir: Path,
    logger: logging.Logger,
    qc_patch_size: int,
    n_qc_patches: int,
    summary_suffix: str = "",
) -> pd.DataFrame:
    all_results = []
    n_samples = len(sample_dirs)
    n_params = len(sweep_params)

    for param_index, sweep_param in enumerate(sweep_params, start=1):
        param_tag = sweep_param["param_tag"]
        param_out_dir = out_dir / param_tag
        param_out_dir.mkdir(parents=True, exist_ok=True)

        logger.info("#" * 120)
        logger.info(
            f"[param {param_index}/{n_params}] START parameter group: {param_tag} | "
            f"prob_thresh={sweep_param['prob_thresh']}, "
            f"nms_thresh={sweep_param['nms_thresh']}"
        )

        param_results = []

        for sample_index, sample_dir in enumerate(sample_dirs, start=1):
            sample_name = sample_dir.name

            if is_job_completed(
                sample_dir=sample_dir,
                sweep_param=sweep_param,
                out_dir=out_dir,
                logger=logger,
            ):
                logger.info(
                    f"[sample {sample_index}/{n_samples}] "
                    f"[param {param_index}/{n_params}] "
                    f"sample={sample_name} | {param_tag} | SKIP: completed outputs already exist"
                )

                skip_record = {
                    "sample": sample_name,
                    "param_tag": param_tag,
                    "prob_thresh": sweep_param["prob_thresh"],
                    "nms_thresh": sweep_param["nms_thresh"],
                    "status": "skipped_completed",
                }

                param_results.append(skip_record)
                all_results.append(skip_record)

                pd.DataFrame(param_results).to_csv(
                    param_out_dir / f"{param_tag}__summary_partial{summary_suffix}.csv",
                    index=False,
                )
                pd.DataFrame(all_results).to_csv(
                    out_dir / f"all_parameter_sweep_summary_partial{summary_suffix}.csv",
                    index=False,
                )
                continue

            try:
                result = process_one_sample_one_param_crop(
                    sample_dir=sample_dir,
                    sample_index=sample_index,
                    n_samples=n_samples,
                    param_index=param_index,
                    n_params=n_params,
                    sweep_param=sweep_param,
                    model=model,
                    out_dir=out_dir,
                    fixed_params=FIXED_STARDIST_PARAMS,
                    qc_patch_size=qc_patch_size,
                    n_qc_patches=n_qc_patches,
                    logger=logger,
                )

                param_results.append(result)
                all_results.append(result)

                logger.info(
                    f"[sample {sample_index}/{n_samples}] "
                    f"[param {param_index}/{n_params}] "
                    f"sample={sample_name} | {param_tag} | SUMMARY | "
                    f"n_segmented_objects={result['n_segmented_objects']} | "
                    f"n_assigned_bins={result['n_assigned_bins']} | "
                    f"n_cells={result['n_cells']} | "
                    f"n_bins_per_cell_median={result['n_bins_median']:.2f} | "
                    f"total_counts_per_cell_median={result['total_counts_median']:.2f}"
                )

            except Exception as e:
                logger.exception(
                    f"[sample {sample_index}/{n_samples}] "
                    f"[param {param_index}/{n_params}] "
                    f"sample={sample_name} | {param_tag} | FAILED"
                )

                fail_record = {
                    "sample": sample_name,
                    "param_tag": param_tag,
                    "prob_thresh": sweep_param["prob_thresh"],
                    "nms_thresh": sweep_param["nms_thresh"],
                    "status": "failed",
                    "error": repr(e),
                }

                param_results.append(fail_record)
                all_results.append(fail_record)

            pd.DataFrame(param_results).to_csv(
                param_out_dir / f"{param_tag}__summary_partial{summary_suffix}.csv",
                index=False,
            )
            pd.DataFrame(all_results).to_csv(
                out_dir / f"all_parameter_sweep_summary_partial{summary_suffix}.csv",
                index=False,
            )

            gc.collect()

        param_summary_df = pd.DataFrame(param_results)
        param_summary_path = param_out_dir / f"{param_tag}__summary{summary_suffix}.csv"
        param_summary_df.to_csv(param_summary_path, index=False)

        logger.info(
            f"[param {param_index}/{n_params}] DONE parameter group: {param_tag} | "
            f"summary={param_summary_path}"
        )

    all_summary_df = pd.DataFrame(all_results)
    all_summary_path = out_dir / f"all_parameter_sweep_summary{summary_suffix}.csv"
    all_summary_df.to_csv(all_summary_path, index=False)
    logger.info(f"ALL DONE. Summary saved to: {all_summary_path}")

    return all_summary_df


def write_final_summaries(all_summary_df: pd.DataFrame, out_dir: Path, logger: logging.Logger) -> None:
    pd_local = get_pandas()

    if {"sample", "param_tag", "n_cells"}.issubset(all_summary_df.columns):
        cell_count_table = all_summary_df.pivot_table(
            index="sample",
            columns="param_tag",
            values="n_cells",
            aggfunc="first",
        )
    else:
        cell_count_table = pd_local.DataFrame()

    cell_count_path = out_dir / "cell_count_by_sample_and_parameter.csv"
    cell_count_table.to_csv(cell_count_path)
    logger.info(f"Cell count table saved to: {cell_count_path}")

    parameter_summary_columns = [
        "param_tag",
        "n_success",
        "n_cells_mean",
        "n_cells_median",
        "n_assigned_bins_mean",
        "n_assigned_bins_median",
        "n_bins_per_cell_median_mean",
        "total_counts_per_cell_median_mean",
    ]

    if "status" in all_summary_df.columns:
        success_df = all_summary_df.query("status == 'success'").copy()
    else:
        success_df = pd_local.DataFrame()

    required = {
        "param_tag",
        "sample",
        "n_cells",
        "n_assigned_bins",
        "n_bins_median",
        "total_counts_median",
    }

    if len(success_df) > 0 and required.issubset(success_df.columns):
        param_summary = (
            success_df.groupby("param_tag")
            .agg(
                n_success=("sample", "count"),
                n_cells_mean=("n_cells", "mean"),
                n_cells_median=("n_cells", "median"),
                n_assigned_bins_mean=("n_assigned_bins", "mean"),
                n_assigned_bins_median=("n_assigned_bins", "median"),
                n_bins_per_cell_median_mean=("n_bins_median", "mean"),
                total_counts_per_cell_median_mean=("total_counts_median", "mean"),
            )
            .reset_index()
        )
    else:
        param_summary = pd_local.DataFrame(columns=parameter_summary_columns)

    parameter_summary_path = out_dir / "parameter_level_summary.csv"
    param_summary_alias_path = out_dir / "param_summary.csv"

    param_summary.to_csv(parameter_summary_path, index=False)
    param_summary.to_csv(param_summary_alias_path, index=False)

    logger.info(f"Parameter-level summary saved to: {parameter_summary_path}")
    logger.info(f"Parameter summary alias saved to: {param_summary_alias_path}")


def parse_gpu_list(gpus: str) -> list[str]:
    gpu_list = [x.strip() for x in str(gpus).split(",") if x.strip()]
    if not gpu_list:
        raise ValueError("--gpus must contain at least one GPU id, e.g. --gpus 0,1,2,3")
    return gpu_list


def shard_sample_dirs(
    sample_dirs: list[Path],
    worker_id: int | None,
    num_workers: int | None,
) -> list[Path]:
    if worker_id is None and num_workers is None:
        return sample_dirs

    if worker_id is None or num_workers is None:
        raise ValueError("--worker-id and --num-workers must be provided together.")

    if num_workers <= 0:
        raise ValueError("--num-workers must be positive.")

    if worker_id < 0 or worker_id >= num_workers:
        raise ValueError("--worker-id must be in [0, num_workers).")

    return [
        sample_dir
        for sample_index, sample_dir in enumerate(sample_dirs)
        if sample_index % num_workers == worker_id
    ]


def build_worker_command(args: argparse.Namespace, gpu: str, worker_id: int, num_workers: int) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--gpu",
        str(gpu),
        "--worker-id",
        str(worker_id),
        "--num-workers",
        str(num_workers),
        "--base-dir",
        str(args.base_dir),
        "--out-dir",
        str(args.out_dir),
        "--model-name",
        str(args.model_name),
        "--model-basedir",
        str(args.model_basedir),
        "--default-prob",
        str(args.default_prob),
        "--default-nms",
        str(args.default_nms),
        "--qc-patch-size",
        str(args.qc_patch_size),
        "--n-qc-patches",
        str(args.n_qc_patches),
        "--prob-list",
        *[str(x) for x in args.prob_list],
        "--nms-list",
        *[str(x) for x in args.nms_list],
    ]

    if args.max_samples is not None:
        cmd.extend(["--max-samples", str(args.max_samples)])

    if args.max_params is not None:
        cmd.extend(["--max-params", str(args.max_params)])

    if args.create_done_markers:
        cmd.append("--create-done-markers")

    return cmd


def read_csv_if_nonempty(path: Path):
    pd_local = get_pandas()

    if not path.exists() or path.stat().st_size == 0:
        return None

    try:
        return pd_local.read_csv(path)
    except pd_local.errors.EmptyDataError:
        return None


def merge_worker_summaries(
    out_dir: Path,
    sweep_params: list[dict],
    worker_ids: list[int],
    logger: logging.Logger,
):
    pd_local = get_pandas()
    frames = []

    for worker_id in worker_ids:
        worker_summary_path = out_dir / f"all_parameter_sweep_summary_worker{worker_id}.csv"
        worker_df = read_csv_if_nonempty(worker_summary_path)
        if worker_df is None:
            logger.warning(f"Worker summary is missing or empty: {worker_summary_path}")
            continue

        worker_df["worker_id"] = worker_id
        frames.append(worker_df)

    if frames:
        all_summary_df = pd_local.concat(frames, ignore_index=True)
        sort_cols = [col for col in ["param_tag", "sample", "worker_id"] if col in all_summary_df.columns]
        if sort_cols:
            all_summary_df = all_summary_df.sort_values(sort_cols).reset_index(drop=True)
    else:
        all_summary_df = pd_local.DataFrame()

    all_summary_path = out_dir / "all_parameter_sweep_summary.csv"
    all_summary_df.to_csv(all_summary_path, index=False)
    logger.info(f"Merged worker summaries saved to: {all_summary_path}")

    for sweep_param in sweep_params:
        param_tag = sweep_param["param_tag"]
        param_out_dir = out_dir / param_tag
        param_out_dir.mkdir(parents=True, exist_ok=True)

        if "param_tag" in all_summary_df.columns:
            param_summary_df = all_summary_df.loc[all_summary_df["param_tag"] == param_tag].copy()
        else:
            param_summary_df = pd_local.DataFrame()

        param_summary_path = param_out_dir / f"{param_tag}__summary.csv"
        param_summary_df.to_csv(param_summary_path, index=False)
        logger.info(f"Merged parameter summary saved to: {param_summary_path}")

    write_final_summaries(all_summary_df, out_dir=out_dir, logger=logger)
    return all_summary_df


def run_coordinator(args: argparse.Namespace, out_dir: Path, logger: logging.Logger) -> None:
    gpu_list = parse_gpu_list(args.gpus)
    num_workers = len(gpu_list)

    if args.worker_id is not None:
        raise ValueError("--gpus coordinator mode cannot be combined with --worker-id.")

    sweep_params = build_prob_nms_sweep_params(
        prob_list=args.prob_list,
        nms_list=args.nms_list,
        default_prob=args.default_prob,
        default_nms=args.default_nms,
    )
    if args.max_params is not None:
        sweep_params = sweep_params[: args.max_params]

    logger.info(f"Coordinator mode with GPUs: {gpu_list}")
    logger.info(f"Starting {num_workers} workers.")

    processes = []
    for worker_id, gpu in enumerate(gpu_list):
        cmd = build_worker_command(args, gpu=gpu, worker_id=worker_id, num_workers=num_workers)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        logger.info(f"Starting worker {worker_id}/{num_workers} on GPU {gpu}: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, env=env)
        processes.append((worker_id, gpu, proc))

    failed_workers = []
    for worker_id, gpu, proc in processes:
        return_code = proc.wait()
        if return_code != 0:
            failed_workers.append((worker_id, gpu, return_code))
            logger.error(f"Worker {worker_id} on GPU {gpu} failed with return code {return_code}.")
        else:
            logger.info(f"Worker {worker_id} on GPU {gpu} completed successfully.")

    if failed_workers:
        details = ", ".join(
            f"worker_id={worker_id},gpu={gpu},return_code={return_code}"
            for worker_id, gpu, return_code in failed_workers
        )
        raise RuntimeError(f"One or more workers failed: {details}. Check worker logs under {out_dir / 'logs'}.")

    merge_worker_summaries(
        out_dir=out_dir,
        sweep_params=sweep_params,
        worker_ids=list(range(num_workers)),
        logger=logger,
    )


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.gpus is not None and args.worker_id is None:
        logger = setup_logger(out_dir / "logs", log_suffix="_coordinator")
        logger.info(f"base_dir={args.base_dir}")
        logger.info(f"out_dir={args.out_dir}")
        logger.info(f"gpus={args.gpus}")
        run_coordinator(args, out_dir=out_dir, logger=logger)
        return

    log_suffix = f"_worker{args.worker_id}" if args.worker_id is not None else ""
    summary_suffix = f"_worker{args.worker_id}" if args.worker_id is not None else ""
    logger = setup_logger(out_dir / "logs", log_suffix=log_suffix)

    logger.info(f"base_dir={args.base_dir}")
    logger.info(f"out_dir={args.out_dir}")
    logger.info(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    if args.worker_id is not None:
        logger.info(f"worker_id={args.worker_id}")
        logger.info(f"num_workers={args.num_workers}")

    load_dependencies()
    configure_tensorflow(logger)

    sample_dirs = get_sample_dirs(args.base_dir)
    if args.max_samples is not None:
        sample_dirs = sample_dirs[: args.max_samples]

    sample_dirs = shard_sample_dirs(
        sample_dirs=sample_dirs,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
    )

    sweep_params = build_prob_nms_sweep_params(
        prob_list=args.prob_list,
        nms_list=args.nms_list,
        default_prob=args.default_prob,
        default_nms=args.default_nms,
    )
    if args.max_params is not None:
        sweep_params = sweep_params[: args.max_params]

    logger.info(f"Found {len(sample_dirs)} sample folders under {args.base_dir}")
    for sample_dir in sample_dirs:
        logger.info(f"Sample: {sample_dir.name}")

    logger.info(f"Total samples: {len(sample_dirs)}")
    logger.info(f"Total parameter settings: {len(sweep_params)}")
    logger.info(f"Total jobs: {len(sample_dirs) * len(sweep_params)}")

    if args.create_done_markers:
        create_done_markers_for_existing_outputs(
            sample_dirs=sample_dirs,
            sweep_params=sweep_params,
            out_dir=out_dir,
            logger=logger,
        )

    model = load_stardist_model(
        model_name=args.model_name,
        model_basedir=args.model_basedir,
        logger=logger,
    )

    all_summary_df = run_parameter_sweep(
        sample_dirs=sample_dirs,
        sweep_params=sweep_params,
        model=model,
        out_dir=out_dir,
        logger=logger,
        qc_patch_size=args.qc_patch_size,
        n_qc_patches=args.n_qc_patches,
        summary_suffix=summary_suffix,
    )

    if args.worker_id is None:
        write_final_summaries(all_summary_df, out_dir=out_dir, logger=logger)


if __name__ == "__main__":
    main()
