# Figures: Figs. 2-4; Extended Data Fig. 3
# Provide shared expression preprocessing and MP-scoring helpers.

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence


DEFAULT_INPUT_ROOT = Path("data/visium_hd")
DEFAULT_MP_GENES = Path("data/metaprograms/consensus/mp_genes.csv")
DEFAULT_OUT_DIR = Path("data/metaprograms/predefined_scores")


def load_pipeline_module() -> Any:
    'Import the main pipeline by file path without requiring package setup.'

    path = Path(__file__).resolve().parents[1] / "identify_spatial_metaprograms.py"
    spec = importlib.util.spec_from_file_location("visium_hd_16um_mp", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import shared pipeline module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score pre-defined MP signatures on 16 um Visium HD bins."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument(
        "--h5ad",
        type=Path,
        default=None,
        help=(
            "Optional integrated h5ad input. When set, score one sample at a time "
            "from this h5ad instead of reading Space Ranger output directories."
        ),
    )
    parser.add_argument(
        "--sample-column",
        default="sample",
        help="obs column identifying samples in --h5ad mode (default: sample).",
    )
    parser.add_argument(
        "--counts-layer",
        default=None,
        help=(
            "Raw-count layer in --h5ad mode. Omit to use adata.X, which is assumed "
            "to contain raw UMI counts."
        ),
    )
    parser.add_argument(
        "--spatial-key",
        default="spatial",
        help="obsm key containing x/y coordinates in --h5ad mode (default: spatial).",
    )
    parser.add_argument("--mp-genes", type=Path, default=DEFAULT_MP_GENES,
                        help="mp_genes.csv containing mp_id, gene, and gene_rank columns.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bin-size", default="square_016um")
    parser.add_argument("--sample", action="append", default=None,
                        help="Score one named sample; can be provided multiple times.")
    parser.add_argument("--expected-samples", type=int, default=100)
    parser.add_argument("--min-umis", type=float, default=1)
    parser.add_argument("--min-genes", type=int, default=1)
    parser.add_argument("--max-mito-pct", type=float, default=100.0)
    parser.add_argument(
        "--no-spot-qc",
        action="store_true",
        help=(
            "In --h5ad mode, retain every non-zero-UMI bin rather than applying "
            "in_tissue/UMI/gene/mitochondrial QC. Zero-UMI bins cannot be CPM normalised."
        ),
    )
    parser.add_argument(
        "--no-gene-expression-filter",
        action="store_true",
        help=(
            "In --h5ad mode, retain all h5ad genes after duplicate-symbol collapse, "
            "rather than removing genes with mean log expression <= 0.4."
        ),
    )
    parser.add_argument("--threads", type=int, default=1,
                        help="Threads exposed to numerical libraries while reading/scoring.")
    parser.add_argument("--plots", action="store_true",
                        help="Also write a maximum-MP PNG and MP-score PDF per sample.")
    parser.add_argument("--resume", action="store_true",
                        help="Skip samples with completed score status files.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the entire scoring output directory; incompatible with --resume.")
    args = parser.parse_args()
    if args.expected_samples < 1:
        parser.error("--expected-samples must be positive.")
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite cannot be used together.")
    return args


def prepare_output_dir(args: argparse.Namespace) -> None:
    if args.out_dir.exists() and args.overwrite:
        shutil.rmtree(args.out_dir)
    if args.out_dir.exists() and not args.resume and any(args.out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is non-empty: {args.out_dir}. "
            "Use --resume, --overwrite, or a new --out-dir."
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("scores", "status", "figures"):
        (args.out_dir / name).mkdir(exist_ok=True)


def setup_logging(out_dir: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "run.log", mode="a")],
        force=True,
    )


def load_clusters(mp_genes_path: Path, pipeline: Any) -> list[dict[str, Any]]:
    'Load signatures in the cluster structure required by pipeline.score_mps().'

    if not mp_genes_path.is_file():
        raise FileNotFoundError(f"MP gene file not found: {mp_genes_path}")
    frame = pipeline.pd.read_csv(mp_genes_path)
    required = {"mp_id", "gene", "gene_rank"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{mp_genes_path} is missing columns: {sorted(missing)}")
    if frame["mp_id"].isna().any() or frame["gene"].isna().any():
        raise ValueError(f"{mp_genes_path} contains missing MP IDs or genes.")

    clusters: list[dict[str, Any]] = []
    for mp_id, group in frame.groupby("mp_id", sort=False):
        group = group.sort_values("gene_rank")
        genes = tuple(group["gene"].astype(str).str.strip().str.upper())
        if len(genes) != len(set(genes)):
            raise ValueError(f"{mp_id}: duplicate genes found in the signature.")
        if not genes:
            raise ValueError(f"{mp_id}: empty gene signature.")
        clusters.append({"mp_id": str(mp_id), "genes": genes})
    if not clusters:
        raise ValueError(f"No MP signatures found in {mp_genes_path}")
    return clusters


def status_path(out_dir: Path, sample: str) -> Path:
    return out_dir / "status" / f"{sample}.json"


def read_completed_status(out_dir: Path, sample: str) -> dict[str, Any] | None:
    path = status_path(out_dir, sample)
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        status = json.load(handle)
    if not status.get("complete"):
        return None
    score_path = Path(status.get("score_path", ""))
    if not score_path.is_file():
        return None
    return status


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def composition_rows(sample: str, table: Any, score_path: Path) -> list[dict[str, Any]]:
    frequencies = table["max_mp"].value_counts(normalize=True)
    return [
        {
            "sample": sample,
            "mp_id": str(mp_id),
            "fraction_bins": float(fraction),
            "score_path": str(score_path),
        }
        for mp_id, fraction in frequencies.items()
    ]


def discover_h5ad_samples(h5ad: Any, args: argparse.Namespace, pipeline: Any) -> list[str]:
    'Return validated sample IDs from an integrated, backed h5ad.'

    if args.sample_column not in h5ad.obs.columns:
        available = ", ".join(map(str, h5ad.obs.columns))
        raise KeyError(
            f"h5ad obs does not contain --sample-column {args.sample_column!r}. "
            f"Available columns: {available}"
        )
    values = h5ad.obs[args.sample_column]
    if values.isna().any():
        raise ValueError(f"h5ad obs[{args.sample_column!r}] contains missing sample IDs.")
    samples = list(pipeline.pd.Index(values.astype(str)).drop_duplicates())
    if args.sample:
        requested = set(args.sample)
        missing = sorted(requested.difference(samples))
        if missing:
            raise FileNotFoundError("Requested samples not found in h5ad: " + ", ".join(missing))
        samples = [sample for sample in samples if sample in requested]
    elif len(samples) != args.expected_samples:
        raise RuntimeError(
            f"Expected {args.expected_samples} samples in h5ad obs[{args.sample_column!r}], "
            f"found {len(samples)}. Use --sample for a pilot run or pass the correct --expected-samples."
        )
    return samples


def positions_from_h5ad(sample_adata: Any, args: argparse.Namespace, pipeline: Any) -> Any:
    'Make the positional DataFrame expected by the shared score writer.'

    barcodes = sample_adata.obs_names.astype(str)
    positions = pipeline.pd.DataFrame(index=barcodes)
    positions.index.name = "barcode"
    for column in pipeline.POSITION_NUMERIC_COLUMNS:
        if column in sample_adata.obs.columns:
            positions[column] = pipeline.pd.to_numeric(
                sample_adata.obs[column].to_numpy(), errors="coerce"
            ).astype("float64")

    if "in_tissue" not in positions.columns:
        positions["in_tissue"] = 1.0
    elif positions["in_tissue"].isna().any():
        missing = int(positions["in_tissue"].isna().sum())
        raise ValueError(f"{missing} h5ad bins have non-numeric in_tissue values.")

    if args.spatial_key in sample_adata.obsm:
        coordinates = pipeline.np.asarray(sample_adata.obsm[args.spatial_key], dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[0] != sample_adata.n_obs or coordinates.shape[1] < 2:
            raise ValueError(
                f"h5ad obsm[{args.spatial_key!r}] must have shape n_bins x >=2; "
                f"found {coordinates.shape}."
            )


        if "pxl_col_in_fullres" not in positions.columns:
            positions["pxl_col_in_fullres"] = coordinates[:, 0]
        if "pxl_row_in_fullres" not in positions.columns:
            positions["pxl_row_in_fullres"] = coordinates[:, 1]
    return positions


def preprocess_h5ad_sample(sample_adata: Any, sample: str, args: argparse.Namespace, pipeline: Any) -> Any:
    "Reproduce the main pipeline's count QC and sparse normalisation for one h5ad slice."

    if args.counts_layer is None:
        matrix = sample_adata.X
        matrix_source = "X"
    else:
        if args.counts_layer not in sample_adata.layers:
            available = ", ".join(map(str, sample_adata.layers.keys()))
            raise KeyError(
                f"{sample}: counts layer {args.counts_layer!r} is absent. Available layers: {available}"
            )
        matrix = sample_adata.layers[args.counts_layer]
        matrix_source = f"layers[{args.counts_layer!r}]"
    if pipeline.sparse.issparse(matrix):
        matrix = matrix.tocsr().astype(pipeline.np.float32)
    else:
        matrix = pipeline.sparse.csr_matrix(matrix, dtype=pipeline.np.float32)
    if matrix.data.size and pipeline.np.any(matrix.data < 0):
        raise ValueError(f"{sample}: {matrix_source} contains negative values and cannot be raw UMI counts.")

    barcodes = pipeline.np.asarray(sample_adata.obs_names.astype(str))
    raw_genes = (
        sample_adata.var["gene_symbols"]
        if "gene_symbols" in sample_adata.var.columns
        else sample_adata.var_names
    )
    genes = pipeline.canonical_gene_names(raw_genes)
    if genes.size != matrix.shape[1]:
        raise ValueError(f"{sample}: gene-name count does not match h5ad matrix columns.")
    positions = positions_from_h5ad(sample_adata, args, pipeline)

    total_umis = pipeline.np.asarray(matrix.sum(axis=1)).ravel()
    detected_genes = pipeline.np.asarray(matrix.getnnz(axis=1)).ravel()
    mt_mask = pipeline.np.char.startswith(genes, "MT-")
    mt_umis = (
        pipeline.np.asarray(matrix[:, mt_mask].sum(axis=1)).ravel()
        if mt_mask.any() else pipeline.np.zeros_like(total_umis)
    )
    mito_pct = pipeline.np.divide(
        mt_umis * 100.0,
        total_umis,
        out=pipeline.np.zeros_like(total_umis),
        where=total_umis > 0,
    )
    in_tissue = positions["in_tissue"].to_numpy(dtype=float) == 1


    keep = total_umis > 0
    if not args.no_spot_qc:
        keep &= (
            in_tissue
            & (total_umis >= args.min_umis)
            & (detected_genes >= args.min_genes)
            & (mito_pct < args.max_mito_pct)
        )
    if int(keep.sum()) < max(args.ranks):
        raise ValueError(f"{sample}: only {int(keep.sum())} bins pass QC.")

    matrix = matrix[keep].tocsr()
    barcodes = barcodes[keep]
    positions = positions.iloc[pipeline.np.flatnonzero(keep)].copy()
    positions.index = barcodes
    matrix, genes = pipeline.collapse_duplicate_genes(matrix, genes)
    expression = pipeline.log_cpm(matrix)
    gene_mean = pipeline.np.asarray(expression.mean(axis=0)).ravel()
    keep_genes = (
        pipeline.np.ones(expression.shape[1], dtype=bool)
        if args.no_gene_expression_filter
        else gene_mean > 0.4
    )
    expression = expression[:, keep_genes].tocsr()
    genes = genes[keep_genes]
    if expression.shape[1] < max(args.ranks):
        raise ValueError(f"{sample}: only {expression.shape[1]} genes pass expression filtering.")

    qc = {
        "sample": sample,
        "input_source": "h5ad",
        "matrix_source": matrix_source,
        "n_bins_input": int(len(keep)),
        "n_bins_in_tissue": int(in_tissue.sum()),
        "n_bins_qc": int(keep.sum()),
        "n_genes_qc": int(expression.shape[1]),
        "min_umis": args.min_umis,
        "min_genes": args.min_genes,
        "max_mito_pct": args.max_mito_pct,
        "spot_qc_applied": not args.no_spot_qc,
        "gene_expression_filter_applied": not args.no_gene_expression_filter,
    }
    return pipeline.SampleData(sample, expression, genes, barcodes, positions, qc)


def score_samples(
    samples: Sequence[Any],
    clusters: Sequence[dict[str, Any]],
    args: argparse.Namespace,
    pipeline: Any,
    data_loader: Callable[[Any], Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    composition: list[dict[str, Any]] = []
    timings: list[dict[str, Any]] = []
    failures: list[str] = []

    for index, sample_item in enumerate(samples, start=1):
        sample = sample_item.name if isinstance(sample_item, Path) else str(sample_item)
        prior = read_completed_status(args.out_dir, sample) if args.resume else None
        if prior is not None:
            logging.info("[%d/%d] Resuming completed score: %s", index, len(samples), sample)
            composition.extend(prior.get("composition", []))
            timings.append(prior.get("timing", {"sample": sample, "status": "resumed"}))
            continue

        logging.info("[%d/%d] Scoring fixed MPs: %s", index, len(samples), sample)
        started = time.perf_counter()
        try:
            preprocess_started = time.perf_counter()
            data = data_loader(sample_item)
            preprocess_seconds = time.perf_counter() - preprocess_started

            score_started = time.perf_counter()


            table = pipeline.score_mps(data, clusters)
            score_seconds = time.perf_counter() - score_started

            write_started = time.perf_counter()
            output_path = pipeline.write_score_table(table, args.out_dir / "scores" / sample)
            write_seconds = time.perf_counter() - write_started

            plot_seconds = 0.0
            if args.plots:
                plot_started = time.perf_counter()
                pipeline.plot_sample_maps(table, clusters, args)
                plot_seconds = time.perf_counter() - plot_started

            timing = {
                "sample": sample,
                "status": "complete",
                "preprocess_seconds": preprocess_seconds,
                "score_seconds": score_seconds,
                "write_seconds": write_seconds,
                "plot_seconds": plot_seconds,
                "total_seconds": time.perf_counter() - started,
                "n_bins": int(data.log_expression.shape[0]),
                "n_genes": int(data.log_expression.shape[1]),
            }
            rows = composition_rows(sample, table, output_path)
            write_json(
                status_path(args.out_dir, sample),
                {
                    "complete": True,
                    "sample": sample,
                    "score_path": str(output_path),
                    "composition": rows,
                    "timing": timing,
                },
            )
            composition.extend(rows)
            timings.append(timing)
            logging.info("%s complete in %.1fs (%d QC bins).", sample, timing["total_seconds"], timing["n_bins"])
        except Exception as error:
            logging.exception("%s failed during fixed-MP scoring.", sample)
            failures.append(f"{sample}: {error}")
    return composition, timings, failures


def score_h5ad_samples(
    h5ad: Any, samples: Sequence[str], clusters: Sequence[dict[str, Any]], args: argparse.Namespace, pipeline: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    'Slice one sample at a time from a backed integrated h5ad and score it.'

    sample_values = h5ad.obs[args.sample_column].astype(str).to_numpy()

    def load_one(sample: str) -> Any:
        mask = pipeline.np.asarray(sample_values == sample)


        sample_adata = h5ad[mask].to_memory()
        return preprocess_h5ad_sample(sample_adata, sample, args, pipeline)

    return score_samples(samples, clusters, args, pipeline, load_one)


def main() -> None:
    args = parse_args()


    args.ranks = list(range(2, 12))
    args.nmf_parallel_runs = 1
    prepare_output_dir(args)
    setup_logging(args.out_dir)

    pipeline = load_pipeline_module()


    pipeline.configure_thread_environment(args)
    pipeline.load_dependencies()
    clusters = load_clusters(args.mp_genes, pipeline)
    logging.info("Loaded %d fixed MP signatures from %s", len(clusters), args.mp_genes)

    h5ad = None
    if args.h5ad is None:
        samples = pipeline.discover_samples(args.input_root, args.sample)
        pipeline.validate_samples(samples, args)
        composition, timings, failures = score_samples(
            samples,
            clusters,
            args,
            pipeline,
            lambda sample_dir: pipeline.read_and_preprocess_sample(sample_dir, args),
        )
        sample_count = len(samples)
        input_mode = "space_ranger_directories"
    else:
        if not args.h5ad.is_file():
            raise FileNotFoundError(f"h5ad file not found: {args.h5ad}")
        logging.info("Opening integrated h5ad: %s", args.h5ad)
        h5ad = pipeline.sc.read_h5ad(args.h5ad)
        try:
            samples = discover_h5ad_samples(h5ad, args, pipeline)
            composition, timings, failures = score_h5ad_samples(h5ad, samples, clusters, args, pipeline)
            sample_count = len(samples)
            input_mode = "integrated_h5ad"
        finally:
            h5ad.file.close()

    pipeline.pd.DataFrame(composition).to_csv(args.out_dir / "sample_mp_composition.csv", index=False)
    pipeline.pd.DataFrame(timings).to_csv(args.out_dir / "score_timings.csv", index=False)
    write_json(
        args.out_dir / "metadata.json",
        {
            "mp_genes": str(args.mp_genes),
            "n_mps": len(clusters),
            "n_requested_samples": sample_count,
            "n_failed_samples": len(failures),
            "input_mode": input_mode,
            "h5ad": None if args.h5ad is None else str(args.h5ad),
            "parameters": {
                "bin_size": args.bin_size,
                "sample_column": args.sample_column,
                "counts_layer": args.counts_layer,
                "spatial_key": args.spatial_key,
                "min_umis": args.min_umis,
                "min_genes": args.min_genes,
                "max_mito_pct": args.max_mito_pct,
                "spot_qc_applied": not args.no_spot_qc,
                "gene_expression_filter_applied": not args.no_gene_expression_filter,
                "plots": args.plots,
            },
            "score_definition": (
                "For every retained bin and every MP: mean log2(1 + CPM/10) expression "
                "after per-gene centering within each sample; requires >=50% signature "
                "gene coverage. max_mp is derived afterwards by argmax."
            ),
            "failures": failures,
        },
    )
    if failures:
        raise RuntimeError(
            "One or more samples failed during scoring. Re-run with --resume after resolving them:\n"
            + "\n".join(failures)
        )
    logging.info("Completed fixed-MP scoring for %d samples.", sample_count)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        logging.error("Run failed: %s", error)
        raise
