# Figures: Supplementary Fig. 1e-g
# Expand nuclei and benchmark full-cell bin assignment.

from __future__ import annotations

import argparse
import gc
import logging
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import watershed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_nuclear_segmentation as seg


LOGGER_NAME = "visium_hd_stardist_cyto_pipeline"

CYTO_LABEL_TIF_NAME = "__stardist_cyto_labels_crop.tif"
CYTO_H5AD_NAME = "__stardist_cyto_cell_2um_aggregated.h5ad"

DEFAULT_MIN_AREA_PX = 5
DEFAULT_COMPACTNESS = 0.1

LABEL_TIF_RE = re.compile(
    r"^(?P<sample>.+?)__(?P<tag>prob[0-9.p]+_nms[0-9.p]+)__stardist_labels_crop\.tif$"
)


def parse_label_tif_filename(name: str) -> dict:
    'Split a saved label-TIF filename into sample_name and param_tag.'
    m = LABEL_TIF_RE.match(name)
    if m is None:
        return {}
    return {"sample": m.group("sample"), "param_tag": m.group("tag")}


def discover_label_tifs(seg_out_dir: Path) -> list[dict]:
    if not seg_out_dir.exists():
        raise SystemExit(f"--seg-out-dir does not exist: {seg_out_dir}")

    jobs = []

    for tif in sorted(seg_out_dir.rglob("*.tif")):
        if "__stardist_labels_crop.tif" not in tif.name:
            continue

        info = parse_label_tif_filename(tif.name)
        if info:
            jobs.append({**info, "nuclei_label_tif": tif})

    return jobs


def get_job_paths(job: dict, out_dir: Path) -> tuple[Path, Path, Path, Path]:
    sample_out_dir = out_dir / job["param_tag"] / job["sample"]
    cyto_label_tif = sample_out_dir / (job["sample"] + CYTO_LABEL_TIF_NAME)
    out_h5ad = sample_out_dir / (job["sample"] + CYTO_H5AD_NAME)
    done_marker = sample_out_dir / (job["sample"] + f"__{job['param_tag']}__cyto_DONE.txt")
    return sample_out_dir, cyto_label_tif, out_h5ad, done_marker


def is_job_completed(job: dict, out_dir: Path) -> bool:
    _, cyto_label_tif, out_h5ad, done_marker = get_job_paths(job, out_dir)

    if not (done_marker.exists() and cyto_label_tif.exists() and out_h5ad.exists()):
        return False

    try:
        adata_tmp = seg.sc.read_h5ad(out_h5ad, backed="r")
        ok = adata_tmp.n_obs > 0 and adata_tmp.n_vars > 0
        adata_tmp.file.close()
        return ok
    except Exception:
        return False


def read_nuclei_labels_crop(tif_path: Path) -> tuple[np.ndarray, dict]:
    'Read a saved nuclei label TIF (uint32 YX, possibly with a singleton plane axis).'
    arr = seg.tifffile.imread(tif_path)

    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim != 2:
        raise ValueError(f"Unexpected label TIF shape: {arr.shape}")

    labels = arr.astype(np.int64)

    if labels.dtype.kind not in "iu" or labels.ndim != 2:
        raise ValueError(f"Label TIF is not an integer 2D array: {labels.shape} {labels.dtype}")

    if int(labels.max()) < 1:
        raise ValueError("Label TIF contains no segmented nuclei (max label = 0).")

    return labels, {"shape": labels.shape, "max_label": int(labels.max())}


def expand_nuclei_to_cells(
    nuclei_labels: np.ndarray,
    region_mask: np.ndarray,
    min_area_px: int = DEFAULT_MIN_AREA_PX,
    compactness: float = DEFAULT_COMPACTNESS,
) -> dict:
    'Extend nucleus labels to full cell boundaries inside the tissue region.'
    nuclei_labels = np.asarray(nuclei_labels).astype(np.int64)
    region_mask = np.asarray(region_mask).astype(bool)

    max_label = int(nuclei_labels.max())
    object_area = np.bincount(nuclei_labels.ravel(), minlength=max_label + 1)
    region_area = np.bincount(nuclei_labels[region_mask].ravel(), minlength=max_label + 1)
    overlap_fraction = region_area / np.maximum(object_area, 1)

    keep = (overlap_fraction >= 0.5) & (object_area >= min_area_px)
    keep[0] = False

    seed = nuclei_labels.copy()
    seed[~keep[nuclei_labels]] = 0
    seed[~region_mask] = 0

    if int(keep.sum()) == 0:
        raise ValueError("No nuclei overlap the tissue region after filtering.")


    distance = distance_transform_edt(seed > 0).astype(np.float32)

    try:
        cells = watershed(
            -distance,
            markers=seed.astype(np.int32),
            mask=region_mask,
            watershed_line=False,
            compactness=compactness,
        )
    except TypeError:

        cells = watershed(
            -distance,
            markers=seed.astype(np.int32),
            mask=region_mask,
            watershed_line=False,
        )

    del distance
    cells = cells.astype(np.int64)
    cells[~region_mask] = 0

    area_counts = np.bincount(cells.ravel(), minlength=int(cells.max()) + 1)
    cell_area = area_counts[1:]
    median_area = float(np.median(cell_area)) if cell_area.size else float("nan")

    return {
        "cells": cells,
        "n_kept_nuclei": int(keep.sum()),
        "n_cells_expanded": len(area_counts) - 1,
        "median_cell_area_px": median_area,
        "n_cytoplasm_pixels_gained": int(((cells > 0) & ~(nuclei_labels > 0)).sum()),
        "nuclei_pixel_fraction": float((nuclei_labels > 0).mean()),
        "cyto_cell_pixel_fraction": float((cells > 0).mean()),
        "region_pixel_fraction": float(region_mask.mean()),
    }


def find_sample_dir(nuclei_label_tif: Path, sample_name: str, base_dir: Path | None) -> Path:
    'Find the sample dir (holding outs/binned_outputs/square_002um) that owns this label TIF.'
    if base_dir is not None:
        direct = base_dir / sample_name
        probe = direct / "outs" / "binned_outputs" / "square_002um" / "filtered_feature_bc_matrix.h5"
        if probe.exists():
            return direct

    for d in [nuclei_label_tif.parent, *nuclei_label_tif.parents]:
        probe = d / "outs" / "binned_outputs" / "square_002um" / "filtered_feature_bc_matrix.h5"
        if probe.exists():
            return d

    raise FileNotFoundError(
        f"Could not locate the sample dir (with outs/binned_outputs/square_002um) for "
        f"{sample_name}. Searched base_dir={base_dir} and upward from {nuclei_label_tif}"
    )


def process_one_job(
    job: dict,
    job_index: int,
    n_jobs: int,
    out_dir: Path,
    qc_patch_size: int,
    n_qc_patches: int,
    min_area_px: int,
    compactness: float,
    base_dir: Path | None,
    logger: logging.Logger,
) -> dict:
    sample_name = job["sample"]
    param_tag = job["param_tag"]
    nuclei_label_tif = job["nuclei_label_tif"]

    sample_out_dir, cyto_label_tif, out_h5ad, done_marker = get_job_paths(job, out_dir)
    sample_qc_dir = sample_out_dir / "qc"
    sample_out_dir.mkdir(parents=True, exist_ok=True)
    sample_qc_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 120)
    logger.info(f"[job {job_index}/{n_jobs}] sample={sample_name} | param={param_tag} | START")

    sample_dir = find_sample_dir(nuclei_label_tif, sample_name, base_dir=base_dir)
    nuclei_labels, label_info = read_nuclei_labels_crop(nuclei_label_tif)
    logger.info(f"[job {job_index}/{n_jobs}] {sample_name} | {param_tag} | "
                f"nuclei labels shape={label_info['shape']} max_label={label_info['max_label']}")

    adata_2um, scalefactors = seg.read_visium_hd_2um(sample_dir, logger=logger)
    tif_path = seg.find_unique_tif(sample_dir)
    image_shape = seg.get_tif_shape(tif_path)

    bbox = seg.compute_capture_bbox_from_bins(
        coords_full=adata_2um.obsm["spatial"],
        image_shape=image_shape,
        scalefactors=scalefactors,
        padding_px=None,
    )


    if (bbox[3] - bbox[1], bbox[2] - bbox[0]) != nuclei_labels.shape:
        raise ValueError(
            f"Saved nuclei label shape {nuclei_labels.shape} does not match recomputed crop "
            f"bbox size {(bbox[3] - bbox[1], bbox[2] - bbox[0])}. bbox_fullres={bbox}. Refusing."
        )

    img_crop_rgb = seg.read_tif_crop(tif_path=tif_path, bbox=bbox, logger=logger)
    region_mask_crop, _ = seg.make_segmentation_region_mask_from_bins_crop(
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

    expansion = expand_nuclei_to_cells(
        nuclei_labels=nuclei_labels,
        region_mask=region_mask_crop,
        min_area_px=min_area_px,
        compactness=compactness,
    )
    cells_crop = expansion["cells"]
    logger.info(f"[job {job_index}/{n_jobs}] {sample_name} | {param_tag} | "
                f"kept_nuclei={expansion['n_kept_nuclei']} cells_after_expansion="
                f"{expansion['n_cells_expanded']} median_area_px="
                f"{expansion['median_cell_area_px']:.1f}")

    seg.tifffile.imwrite(cyto_label_tif, cells_crop.astype(np.uint32), compression="zlib")

    qc_paths = seg.save_three_random_segmentation_qc_crop(
        img_crop_rgb=img_crop_rgb,
        region_mask_crop=region_mask_crop,
        labels_crop=cells_crop,
        out_dir=sample_qc_dir,
        sample_name=sample_name,
        param_tag=param_tag,
        bbox=bbox,
        patch_size=qc_patch_size,
        n_patches=n_qc_patches,
        seed=job_index * 1000,
        logger=logger,
    )

    bin_labels, _ = seg.assign_bins_to_labels_crop(adata_2um, cells_crop, bbox=bbox)
    n_assigned_bins = int((bin_labels > 0).sum())
    adata_cell = seg.aggregate_bins_to_cells(adata_2um, label_key="stardist_label", min_bins_per_cell=1)
    cell_summary = seg.summarize_adata_cell(adata_cell)
    logger.info(f"[job {job_index}/{n_jobs}] {sample_name} | {param_tag} | "
                f"assigned_bins={n_assigned_bins}/{adata_2um.n_obs} n_cells="
                f"{cell_summary['n_cells']} median_bins={cell_summary['n_bins_median']:.1f} "
                f"median_counts={cell_summary['total_counts_median']:.1f}")

    adata_cell.uns["sample"] = sample_name
    adata_cell.uns["source_sample_dir"] = str(sample_dir)
    adata_cell.uns["source_tif"] = str(tif_path)
    adata_cell.uns["parameter_tag"] = param_tag
    adata_cell.uns["segmentation"] = "cytoplasm_expansion"
    adata_cell.uns["nuclei_label_tif"] = str(nuclei_label_tif)
    adata_cell.uns["stardist_params"] = {"prob_thresh": None, "nms_thresh": None}
    adata_cell.uns["expansion_params"] = {
        "method": "region-mask-constrained watershed",
        "min_area_px": int(min_area_px),
        "compactness": float(compactness),
    }
    adata_cell.uns["label_tif_is_crop"] = True
    adata_cell.uns["label_tif_path"] = str(cyto_label_tif)
    adata_cell.uns["crop_bbox_fullres"] = {k: int(v) for k, v in zip(("x0", "y0", "x1", "y1"), bbox)}
    adata_cell.uns["n_segmented_objects"] = int(expansion["n_kept_nuclei"])
    adata_cell.uns["n_cells_after_expansion"] = int(expansion["n_cells_expanded"])
    adata_cell.uns["n_assigned_bins"] = int(n_assigned_bins)
    adata_cell.uns.update(cell_summary)
    adata_cell.uns = seg.make_h5ad_safe(dict(adata_cell.uns))

    adata_cell.write_h5ad(out_h5ad, compression="gzip")

    with open(done_marker, "w") as f:
        f.write(f"sample={sample_name}\nparam_tag={param_tag}\n"
                f"n_cells={cell_summary['n_cells']}\nn_assigned_bins={n_assigned_bins}\n"
                f"finished_at={datetime.now().isoformat()}\n")

    logger.info(f"[job {job_index}/{n_jobs}] sample={sample_name} | param={param_tag} | DONE")

    result = {
        "sample": sample_name,
        "param_tag": param_tag,
        "prob_thresh": None,
        "nms_thresh": None,
        "status": "success",
        "segmentation": "cytoplasm_expansion",
        "n_segmented_objects": int(expansion["n_kept_nuclei"]),
        "n_cells_after_expansion": int(expansion["n_cells_expanded"]),
        "n_assigned_bins": int(n_assigned_bins),
        "n_total_bins": int(adata_2um.n_obs),
        "n_cytoplasm_pixels_gained": int(expansion["n_cytoplasm_pixels_gained"]),
        "nuclei_pixel_fraction": float(expansion["nuclei_pixel_fraction"]),
        "cyto_cell_pixel_fraction": float(expansion["cyto_cell_pixel_fraction"]),
        "region_pixel_fraction": float(expansion["region_pixel_fraction"]),
        **cell_summary,
        "crop_x0": int(bbox[0]),
        "crop_y0": int(bbox[1]),
        "crop_x1": int(bbox[2]),
        "crop_y1": int(bbox[3]),
        "crop_h": int(bbox[3] - bbox[1]),
        "crop_w": int(bbox[2] - bbox[0]),
        "out_h5ad": str(out_h5ad),
        "label_tif": str(cyto_label_tif),
        "qc_patch_1": qc_paths[0] if len(qc_paths) > 0 else None,
        "qc_patch_2": qc_paths[1] if len(qc_paths) > 1 else None,
        "qc_patch_3": qc_paths[2] if len(qc_paths) > 2 else None,
    }

    del img_crop_rgb, region_mask_crop, cells_crop, nuclei_labels, adata_2um, adata_cell
    gc.collect()

    return result


def shard_jobs(jobs: list[dict], worker_id: int, num_workers: int) -> list[dict]:
    return [j for i, j in enumerate(jobs) if i % num_workers == worker_id]


def merge_worker_summaries(out_dir: Path, num_workers: int, logger: logging.Logger) -> "pd.DataFrame":
    'Concat per-worker partial summary CSVs into the global summary.'
    import pandas as pd

    frames = []

    for worker_id in range(num_workers):
        path = out_dir / f"all_cyto_sweep_summary_worker{worker_id}.csv"
        if not path.exists() or path.stat().st_size == 0:
            logger.warning(f"Worker summary missing or empty: {path}")
            continue
        df = pd.read_csv(path)
        df["worker_id"] = worker_id
        frames.append(df)

    if frames:
        all_summary_df = pd.concat(frames, ignore_index=True)
    else:
        all_summary_df = pd.DataFrame()

    all_summary_df.to_csv(out_dir / "all_cyto_sweep_summary.csv", index=False)
    logger.info(f"Merged worker summaries saved to: {out_dir / 'all_cyto_sweep_summary.csv'}")
    return all_summary_df


def run_all_jobs(
    jobs: list[dict],
    out_dir: Path,
    logger: logging.Logger,
    qc_patch_size: int,
    n_qc_patches: int,
    min_area_px: int,
    compactness: float,
    base_dir: Path | None,
    worker_id: int = 0,
    num_workers: int = 1,
) -> "pd.DataFrame":
    all_results = []
    n_jobs = len(jobs)

    for job_index, job in enumerate(jobs, start=1):
        sample_name = job["sample"]
        param_tag = job["param_tag"]
        (out_dir / param_tag).mkdir(parents=True, exist_ok=True)

        if is_job_completed(job, out_dir=out_dir):
            logger.info(f"[job {job_index}/{n_jobs}] {sample_name} | {param_tag} | SKIP: outputs exist")
            all_results.append({
                "sample": sample_name,
                "param_tag": param_tag,
                "prob_thresh": None,
                "nms_thresh": None,
                "status": "skipped_completed",
                "segmentation": "cytoplasm_expansion",
            })
            continue

        try:
            all_results.append(process_one_job(
                job=job,
                job_index=job_index,
                n_jobs=n_jobs,
                out_dir=out_dir,
                qc_patch_size=qc_patch_size,
                n_qc_patches=n_qc_patches,
                min_area_px=min_area_px,
                compactness=compactness,
                base_dir=base_dir,
                logger=logger,
            ))
        except Exception as e:
            logger.exception(f"[job {job_index}/{n_jobs}] {sample_name} | {param_tag} | FAILED")
            all_results.append({
                "sample": sample_name,
                "param_tag": param_tag,
                "prob_thresh": None,
                "nms_thresh": None,
                "status": "failed",
                "segmentation": "cytoplasm_expansion",
                "error": repr(e),
            })

        seg.pd.DataFrame(all_results).to_csv(
            out_dir / f"all_cyto_sweep_summary_worker{worker_id}.csv",
            index=False,
        )
        gc.collect()

    all_summary_df = seg.pd.DataFrame(all_results)
    all_summary_df.to_csv(out_dir / f"all_cyto_sweep_summary_worker{worker_id}.csv", index=False)
    logger.info(f"Worker {worker_id} DONE. Partial summary: "
                f"{out_dir / f'all_cyto_sweep_summary_worker{worker_id}.csv'}")
    return all_summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read saved StarDist nuclei label TIFs, expand nuclei to full cell "
            "boundaries with a region-mask-constrained watershed, and write the "
            "same summary CSVs / QC figures as benchmark_nuclear_segmentation.py."
        )
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Base directory containing sample subdirs (each with outs/).",
    )
    parser.add_argument(
        "--seg-out-dir",
        type=Path,
        required=True,
        help="Directory holding the original segmentation outputs (nuclei label TIFs).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory where the cytoplasm-expanded outputs will be written.",
    )
    parser.add_argument(
        "--min-area-px",
        type=int,
        default=DEFAULT_MIN_AREA_PX,
        help="Minimum nucleus area (px) to keep before expansion. Default: 5.",
    )
    parser.add_argument(
        "--compactness",
        type=float,
        default=DEFAULT_COMPACTNESS,
        help="skimage watershed compactness for rounder cell shapes. Default: 0.1.",
    )
    parser.add_argument("--max-jobs", type=int, default=None, help="Only process the first N jobs.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of parallel worker processes. Jobs (sample x param) are sharded "
        "across workers; each worker writes its own partial summary. Default: 1 (serial).",
    )
    parser.add_argument("--qc-patch-size", type=int, default=2000)
    parser.add_argument("--n-qc-patches", type=int, default=3)
    parser.add_argument(
        "--worker-id",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--param-tag",
        default=None,
        help="Only process jobs whose param_tag matches (e.g. prob0p005_nms0p3).",
    )
    return parser.parse_args()


def _build_worker_command(args: argparse.Namespace, worker_id: int) -> list[str]:
    'Re-run this same script as a subprocess worker (avoids fork-with-TensorFlow issues).'
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--base-dir",
        str(args.base_dir),
        "--seg-out-dir",
        str(args.seg_out_dir),
        "--out-dir",
        str(args.out_dir),
        "--min-area-px",
        str(args.min_area_px),
        "--compactness",
        str(args.compactness),
        "--qc-patch-size",
        str(args.qc_patch_size),
        "--n-qc-patches",
        str(args.n_qc_patches),
        "--num-workers",
        str(args.num_workers),
        "--worker-id",
        str(worker_id),
    ]
    if args.param_tag:
        cmd += ["--param-tag", args.param_tag]
    if args.max_jobs:
        cmd += ["--max-jobs", str(args.max_jobs)]
    return cmd


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.base_dir) if args.base_dir else None


    if args.num_workers > 1 and args.worker_id is None:
        logger = seg.setup_logger(out_dir / "logs", log_suffix="_coordinator")
        logger.info(f"Coordinator starting {args.num_workers} worker processes.")
        logger.info(f"seg_out_dir={args.seg_out_dir} out_dir={out_dir} num_workers={args.num_workers}")


        all_jobs = discover_label_tifs(args.seg_out_dir)
        if args.param_tag:
            all_jobs = [j for j in all_jobs if j["param_tag"] == args.param_tag]
        if args.max_jobs:
            all_jobs = all_jobs[: args.max_jobs]

        for w in range(args.num_workers):
            w_jobs = shard_jobs(all_jobs, w, args.num_workers)
            logger.info(
                f"Worker {w}: {len(w_jobs)} jobs -> {', '.join(j['sample'] for j in w_jobs[:5])}"
                + (" ..." if len(w_jobs) > 5 else "")
            )

        procs = [
            subprocess.Popen(_build_worker_command(args, w))
            for w in range(args.num_workers)
        ]

        failed = False
        for w, proc in enumerate(procs):
            rc = proc.wait()
            if rc != 0:
                failed = True
                logger.error(f"Worker {w} failed with return code {rc}.")
            else:
                logger.info(f"Worker {w} completed successfully.")

        if failed:
            raise RuntimeError("One or more workers failed. Check logs under " f"{out_dir / 'logs'}.")

        all_summary_df = merge_worker_summaries(out_dir, args.num_workers, logger)
        seg.write_final_summaries(all_summary_df, out_dir=out_dir, logger=logger)
        return


    logger = seg.setup_logger(out_dir / "logs")
    worker_id = args.worker_id if args.worker_id is not None else 0
    logger.info(f"base_dir={base_dir} seg_out_dir={args.seg_out_dir} out_dir={out_dir}")
    logger.info(f"worker_id={worker_id} num_workers={args.num_workers}")
    logger.info(f"min_area_px={args.min_area_px} compactness={args.compactness}")


    seg.load_dependencies()

    jobs = discover_label_tifs(args.seg_out_dir)
    if args.param_tag:
        jobs = [j for j in jobs if j["param_tag"] == args.param_tag]
    if args.max_jobs:
        jobs = jobs[: args.max_jobs]

    jobs = shard_jobs(jobs, worker_id, args.num_workers)

    logger.info(f"Discovered {len(jobs)} jobs for worker {worker_id}")
    for j in jobs:
        logger.info(f"  sample={j['sample']} param={j['param_tag']} tif={j['nuclei_label_tif']}")

    if not jobs:
        logger.warning(f"No jobs for worker {worker_id}. Nothing to do.")
        return

    all_summary_df = run_all_jobs(
        jobs=jobs,
        out_dir=out_dir,
        logger=logger,
        qc_patch_size=args.qc_patch_size,
        n_qc_patches=args.n_qc_patches,
        min_area_px=args.min_area_px,
        compactness=args.compactness,
        base_dir=base_dir,
        worker_id=worker_id,
        num_workers=args.num_workers,
    )

    if args.worker_id is None:
        seg.write_final_summaries(all_summary_df, out_dir=out_dir, logger=logger)


if __name__ == "__main__":
    main()
