# Figures: Extended Data Fig. 3a
# Derive per-sample NMF and Leiden programs from 16-um bins.

from __future__ import annotations

import argparse
import math
import os
import json
import logging
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_INPUT_ROOT = Path("data/visium_hd")
DEFAULT_OUT_DIR = Path("data/metaprograms")
DEFAULT_BIN_SIZE = "square_016um"
POSITION_NUMERIC_COLUMNS = [
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
]


np = None
pd = None
sc = None
sparse = None
NMF = None
AnnData = None
plt = None
PdfPages = None


@dataclass(frozen=True)
class Program:
    'A top-gene program from one NMF factor or Leiden cluster.'

    program_id: str
    source: str
    sample: str
    genes: tuple[str, ...]
    weights: dict[str, float]
    rank: int | None = None
    factor: int | None = None
    cluster: str | None = None


@dataclass
class SampleData:
    'Filtered log-normalised expression and spatial metadata for one sample.'

    sample: str
    log_expression: Any
    genes: Any
    barcodes: Any
    positions: Any
    qc: dict[str, Any]


def load_dependencies() -> None:
    'Load server-only libraries with a single clear error message.'

    global np, pd, sc, sparse, NMF, AnnData, plt, PdfPages
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt_import
        import numpy as np_import
        import pandas as pd_import
        import scanpy as sc_import
        from anndata import AnnData as AnnData_import
        from matplotlib.backends.backend_pdf import PdfPages as PdfPages_import
        from scipy import sparse as sparse_import
        from sklearn.decomposition import NMF as NMF_import
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing Python dependency: "
            f"{exc.name}. Run this script in the Visium HD analysis environment "
            "with numpy, scipy, pandas, scanpy, scikit-learn, leidenalg/igraph, "
            "matplotlib, and pyarrow installed."
        ) from exc

    np = np_import
    pd = pd_import
    sc = sc_import
    sparse = sparse_import
    NMF = NMF_import
    AnnData = AnnData_import
    plt = plt_import
    PdfPages = PdfPages_import


def parse_ranks(value: str) -> list[int]:
    'Parse ``2:11`` or ``2,3,4`` rank syntax.'

    if ":" in value:
        pieces = value.split(":")
        if len(pieces) != 2:
            raise argparse.ArgumentTypeError("Ranks must be START:END or comma-separated.")
        start, end = (int(piece) for piece in pieces)
        if start < 2 or end < start:
            raise argparse.ArgumentTypeError("Ranks must satisfy 2 <= START <= END.")
        return list(range(start, end + 1))
    ranks = sorted({int(piece) for piece in value.split(",") if piece})
    if not ranks or min(ranks) < 2:
        raise argparse.ArgumentTypeError("Ranks must be integers >= 2.")
    return ranks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identify consensus MPs from 16 um Visium HD samples."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bin-size", default=DEFAULT_BIN_SIZE)
    parser.add_argument("--sample", action="append", default=None,
                        help="Process one named sample; can be supplied multiple times.")
    parser.add_argument("--expected-samples", type=int, default=100)
    parser.add_argument("--min-umis", type=float, default=100.0)
    parser.add_argument("--min-genes", type=int, default=50)
    parser.add_argument("--max-mito-pct", type=float, default=20.0)
    parser.add_argument("--ranks", type=parse_ranks, default=parse_ranks("2:11"))
    parser.add_argument("--n-init", type=int, default=5,
                        help="Random NMF starts per rank; best reconstruction is retained.")
    parser.add_argument(
        "--threads", type=int, default=1,
        help="Total CPU threads available to NMF/BLAS. Default 1 is safest for memory.",
    )
    parser.add_argument(
        "--nmf-parallel-runs", type=int, default=1,
        help="Concurrent NMF initialisations within one rank; default 1 avoids extra memory.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--top-genes", type=int, default=50)
    parser.add_argument("--n-hvg", type=int, default=7000)
    parser.add_argument("--n-pcs", type=int, default=20)
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument("--leiden-resolution", type=float, default=1.0)
    parser.add_argument(
        "--skip-plots", action="store_true",
        help="Skip per-sample spatial PDF/PNG and composition heatmap after score-table export.",
    )
    parser.add_argument("--resume", action="store_true",
                        help="Reuse complete per-sample programs and skip their refit.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing output directory. Cannot be used with --resume.")
    return parser.parse_args()


def configure_thread_environment(args: argparse.Namespace) -> None:
    'Set thread limits before NumPy/scikit-learn are imported.'

    if args.threads < 1:
        raise ValueError("--threads must be >= 1.")
    if args.nmf_parallel_runs < 1:
        raise ValueError("--nmf-parallel-runs must be >= 1.")
    for variable in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[variable] = str(args.threads)


def thread_limit_context(limit: int) -> Any:
    'Limit native numerical libraries if threadpoolctl is available.'

    try:
        from threadpoolctl import threadpool_limits
    except ModuleNotFoundError:
        return nullcontext()
    return threadpool_limits(limits=limit)


def setup_output_dir(args: argparse.Namespace) -> None:
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite cannot be used together.")
    if args.out_dir.exists() and args.overwrite:
        shutil.rmtree(args.out_dir)
    if args.out_dir.exists() and not args.resume and any(args.out_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is non-empty: {args.out_dir}. "
            "Use --resume or --overwrite."
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for dirname in ["per_sample", "consensus", "scores", "figures"]:
        (args.out_dir / dirname).mkdir(exist_ok=True)


def setup_logging(out_dir: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out_dir / "run.log", mode="a"),
        ],
    )


def discover_samples(input_root: Path, requested: Iterable[str] | None) -> list[Path]:
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist or is not a directory: {input_root}")
    samples = sorted(
        path for path in input_root.iterdir()
        if path.is_dir() and not path.name.endswith("_backup")
    )
    if requested:
        requested_set = set(requested)
        samples = [path for path in samples if path.name in requested_set]
        missing = sorted(requested_set - {path.name for path in samples})
        if missing:
            raise FileNotFoundError("Requested samples not found: " + ", ".join(missing))
    return samples


def matrix_path_for(sample_dir: Path, bin_size: str) -> Path:
    return sample_dir / "outs" / "binned_outputs" / bin_size / "filtered_feature_bc_matrix.h5"


def validate_samples(samples: Sequence[Path], args: argparse.Namespace) -> None:
    if not args.sample and len(samples) != args.expected_samples:
        raise RuntimeError(
            f"Expected {args.expected_samples} non-backup samples, found {len(samples)}. "
            "Use --sample for a pilot run or correct the input root."
        )
    missing = [str(matrix_path_for(path, args.bin_size)) for path in samples
               if not matrix_path_for(path, args.bin_size).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} sample(s) are missing the {args.bin_size} matrix:\n"
            + "\n".join(missing)
        )


def read_positions(bin_dir: Path, barcodes: Any) -> Any:
    'Read standard Visium spatial positions and return them aligned to barcodes.'

    spatial_dir = bin_dir / "spatial"
    parquet_path = spatial_dir / "tissue_positions.parquet"
    csv_path = spatial_dir / "tissue_positions_list.csv"
    if parquet_path.is_file():
        positions = pd.read_parquet(parquet_path)
    elif csv_path.is_file():


        positions = pd.read_csv(csv_path, header=None, low_memory=False)
        if positions.shape[1] < 6:
            raise ValueError(f"Unexpected spatial CSV shape: {positions.shape}")
        positions = positions.iloc[:, :6]
        positions.columns = [
            "barcode", "in_tissue", "array_row", "array_col",
            "pxl_row_in_fullres", "pxl_col_in_fullres",
        ]
        first_barcode = str(positions.iloc[0]["barcode"]).strip().lower()
        first_in_tissue = str(positions.iloc[0]["in_tissue"]).strip().lower()
        if first_barcode in {"barcode", "barcodes"} and first_in_tissue == "in_tissue":
            positions = positions.iloc[1:].copy()
    else:
        raise FileNotFoundError(f"Missing tissue positions in {spatial_dir}")

    if "barcode" not in positions.columns or "in_tissue" not in positions.columns:
        raise ValueError(f"Spatial positions in {spatial_dir} require barcode and in_tissue columns.")
    positions = positions.copy()
    keep_columns = ["barcode", *[column for column in POSITION_NUMERIC_COLUMNS if column in positions.columns]]
    positions = positions.loc[:, keep_columns]
    positions["barcode"] = positions["barcode"].astype("string").str.strip()
    positions = positions[positions["barcode"].notna() & positions["barcode"].ne("")].copy()
    for column in POSITION_NUMERIC_COLUMNS:
        if column in positions.columns:
            positions[column] = pd.to_numeric(positions[column], errors="coerce").astype("float64")
    positions = positions.drop_duplicates("barcode").set_index("barcode")
    aligned = positions.reindex(barcodes.astype(str))
    if aligned["in_tissue"].isna().any():
        missing = int(aligned["in_tissue"].isna().sum())
        raise ValueError(
            f"{missing} matrix barcodes have missing or non-numeric in_tissue values in {spatial_dir}."
        )
    return aligned


def collapse_duplicate_genes(matrix: Any, genes: Any) -> tuple[Any, Any]:
    'Sum duplicate gene symbols without converting the expression matrix to dense.'

    unique_genes, inverse = np.unique(genes, return_inverse=True)
    if len(unique_genes) == len(genes):
        return matrix.tocsr(), genes
    mapper = sparse.csr_matrix(
        (np.ones(len(genes), dtype=np.float32), (np.arange(len(genes)), inverse)),
        shape=(len(genes), len(unique_genes)),
    )
    return (matrix @ mapper).tocsr(), unique_genes


def canonical_gene_names(raw_genes: Any) -> Any:
    'Return a fixed-width Unicode, uppercase gene-name array.'

    cleaned: list[str] = []
    for value in np.asarray(raw_genes, dtype=object).ravel():
        is_missing = value is None
        if not is_missing:
            try:

                is_missing = bool(value != value)
            except (TypeError, ValueError):
                is_missing = False
        if not is_missing and pd is not None:
            try:
                is_missing = bool(pd.isna(value))
            except (TypeError, ValueError):
                is_missing = False
        if is_missing:
            cleaned.append("UNNAMED_GENE")
            continue
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8", errors="replace")
        name = str(value).strip()
        cleaned.append(name if name else "UNNAMED_GENE")

    genes = np.asarray(cleaned, dtype=str)
    return np.char.upper(np.char.strip(genes))


def log_cpm(matrix: Any) -> Any:
    "Apply the R workflow's log2(1 + CPM / 10) transform sparsely."

    matrix = matrix.tocsr().astype(np.float32, copy=True)
    library_size = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(library_size <= 0):
        raise ValueError("Zero-library bins reached log_cpm; QC filtering should remove them.")
    matrix = matrix.multiply((1_000_000.0 / library_size)[:, None]).tocsr()
    matrix.data = np.log2(1.0 + matrix.data / 10.0).astype(np.float32, copy=False)
    return matrix


def sparse_positive_gene_center(matrix: Any) -> tuple[Any, Any]:
    'Exactly compute pmax(x - mean_gene, 0) while preserving sparsity.'

    matrix = matrix.tocsr()
    means = np.asarray(matrix.sum(axis=0)).ravel() / matrix.shape[0]
    centered = matrix.tocoo(copy=True)
    centered.data = centered.data - means[centered.col]
    keep = centered.data > 0
    centered = sparse.csr_matrix(
        (centered.data[keep], (centered.row[keep], centered.col[keep])),
        shape=centered.shape,
        dtype=np.float32,
    )
    centered.eliminate_zeros()
    return centered, means.astype(np.float32, copy=False)


def read_and_preprocess_sample(sample_dir: Path, args: argparse.Namespace) -> SampleData:
    'Load counts, apply fixed bin QC, and return sparse log-normalised expression.'

    sample = sample_dir.name
    bin_dir = sample_dir / "outs" / "binned_outputs" / args.bin_size
    adata = sc.read_10x_h5(matrix_path_for(sample_dir, args.bin_size), gex_only=True)
    matrix = adata.X.tocsr().astype(np.float32)
    barcodes = np.asarray(adata.obs_names.astype(str))

    raw_genes = adata.var["gene_symbols"] if "gene_symbols" in adata.var.columns else adata.var_names
    genes = canonical_gene_names(raw_genes)
    if genes.size != matrix.shape[1]:
        raise ValueError(
            f"{sample}: gene-name count ({genes.size}) does not match matrix columns "
            f"({matrix.shape[1]})."
        )

    positions = read_positions(bin_dir, barcodes)
    total_umis = np.asarray(matrix.sum(axis=1)).ravel()
    detected_genes = np.asarray(matrix.getnnz(axis=1)).ravel()
    mt_mask = np.char.startswith(genes, "MT-")
    mt_umis = np.asarray(matrix[:, mt_mask].sum(axis=1)).ravel() if mt_mask.any() else np.zeros_like(total_umis)
    mito_pct = np.divide(mt_umis * 100.0, total_umis, out=np.zeros_like(total_umis), where=total_umis > 0)
    in_tissue = positions["in_tissue"].to_numpy(dtype=float) == 1
    keep = (
        in_tissue
        & (total_umis >= args.min_umis)
        & (detected_genes >= args.min_genes)
        & (mito_pct < args.max_mito_pct)
    )
    if int(keep.sum()) < max(args.ranks):
        raise ValueError(
            f"Only {int(keep.sum())} bins pass QC; fewer than the maximum requested NMF rank."
        )

    matrix = matrix[keep].tocsr()
    barcodes = barcodes[keep]
    positions = positions.iloc[np.flatnonzero(keep)].copy()
    positions.index = barcodes
    matrix, genes = collapse_duplicate_genes(matrix, genes)
    expression = log_cpm(matrix)
    gene_mean = np.asarray(expression.mean(axis=0)).ravel()
    keep_genes = gene_mean > 0.4
    expression = expression[:, keep_genes].tocsr()
    genes = genes[keep_genes]
    if expression.shape[1] < max(args.ranks):
        raise ValueError(
            f"Only {expression.shape[1]} genes pass expression filtering; insufficient for NMF."
        )

    qc = {
        "sample": sample,
        "n_bins_input": int(len(keep)),
        "n_bins_in_tissue": int(in_tissue.sum()),
        "n_bins_qc": int(keep.sum()),
        "n_genes_qc": int(expression.shape[1]),
        "median_umis_qc": float(np.median(total_umis[keep])),
        "median_genes_qc": float(np.median(detected_genes[keep])),
        "median_mito_pct_qc": float(np.median(mito_pct[keep])),
    }
    return SampleData(sample, expression, genes, barcodes, positions, qc)


def top_gene_program(
    program_id: str,
    source: str,
    sample: str,
    genes: Any,
    weights: Any,
    top_genes: int,
    rank: int | None = None,
    factor: int | None = None,
    cluster: str | None = None,
) -> Program:
    order = np.argsort(-np.asarray(weights))[:top_genes]
    selected_genes = tuple(str(genes[index]) for index in order)
    selected_weights = {str(genes[index]): float(weights[index]) for index in order}
    return Program(program_id, source, sample, selected_genes, selected_weights, rank, factor, cluster)


def fit_nmf_attempt(nmf_input: Any, rank: int, attempt: int, args: argparse.Namespace) -> tuple[int, Any, float, int, float]:
    'Fit one NMF initialisation; safe to run concurrently on a shared read-only matrix.'

    started = time.perf_counter()
    model = NMF(
        n_components=rank,
        init="random",
        solver="cd",
        max_iter=args.max_iter,
        random_state=args.seed + rank * 100 + attempt,
    )
    model.fit_transform(nmf_input)
    return attempt, model, float(model.reconstruction_err_), int(model.n_iter_), time.perf_counter() - started


def run_nmf_programs(
    data: SampleData, args: argparse.Namespace
) -> tuple[list[Program], list[dict[str, Any]], dict[str, Any]]:
    'Run sparse NMF fits, optionally parallelising initialisations within a rank.'

    started = time.perf_counter()
    center_started = time.perf_counter()
    nmf_input, _ = sparse_positive_gene_center(data.log_expression)
    center_seconds = time.perf_counter() - center_started
    programs: list[Program] = []
    metrics: list[dict[str, Any]] = []
    max_components = min(nmf_input.shape)
    workers = min(args.nmf_parallel_runs, args.n_init, args.threads)
    threads_per_fit = max(1, args.threads // workers)
    if args.nmf_parallel_runs > workers:
        logging.warning(
            "%s: requested %d concurrent NMF runs but --threads=%d permits %d; using %d.",
            data.sample, args.nmf_parallel_runs, args.threads, workers, workers,
        )
    for rank in args.ranks:
        if rank > max_components:
            logging.warning("%s: skipping rank %d; matrix is %s", data.sample, rank, nmf_input.shape)
            continue
        rank_started = time.perf_counter()
        with thread_limit_context(threads_per_fit):
            if workers == 1:
                results = [fit_nmf_attempt(nmf_input, rank, attempt, args) for attempt in range(args.n_init)]
            else:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="nmf") as executor:
                    results = list(executor.map(
                        lambda attempt: fit_nmf_attempt(nmf_input, rank, attempt, args),
                        range(args.n_init),
                    ))
        rank_seconds = time.perf_counter() - rank_started
        best_attempt, best_model, best_error, _, _ = min(results, key=lambda result: result[2])
        for attempt, _, error, n_iter, wall_seconds in results:
            metrics.append({
                "sample": data.sample,
                "rank": rank,
                "attempt": attempt + 1,
                "reconstruction_error": error,
                "selected": attempt == best_attempt,
                "n_iter": n_iter,
                "attempt_wall_seconds": wall_seconds,
                "rank_wall_seconds": rank_seconds,
                "n_bins": nmf_input.shape[0],
                "n_genes": nmf_input.shape[1],
                "nmf_parallel_workers": workers,
                "threads_per_fit": threads_per_fit,
            })
        logging.info(
            "%s NMF rank %d: %.1fs, best error %.4g, best attempt %d/%d, %d worker(s).",
            data.sample, rank, rank_seconds, best_error, best_attempt + 1, args.n_init, workers,
        )
        for factor, weights in enumerate(best_model.components_, start=1):
            program_id = f"{data.sample}|nmf|k{rank}|f{factor}"
            programs.append(top_gene_program(
                program_id, "nmf", data.sample, data.genes, weights,
                args.top_genes, rank=rank, factor=factor,
            ))
    if not programs:
        raise ValueError(f"{data.sample}: no NMF rank could be fitted.")
    return programs, metrics, {
        "nmf_center_seconds": center_seconds,
        "nmf_total_seconds": time.perf_counter() - started,
        "nmf_parallel_workers": workers,
        "nmf_threads_per_fit": threads_per_fit,
        "nmf_input_bins": nmf_input.shape[0],
        "nmf_input_genes": nmf_input.shape[1],
    }


def run_leiden_programs(data: SampleData, args: argparse.Namespace) -> tuple[list[Program], Any, dict[str, float]]:
    'Derive top-50 Wilcoxon marker programs from sparse per-sample Leiden clusters.'

    started = time.perf_counter()
    clustering = AnnData(X=data.log_expression.copy())
    clustering.obs_names = data.barcodes.astype(str)
    clustering.var_names = data.genes.astype(str)
    n_hvg = min(args.n_hvg, clustering.n_vars)
    hvg_started = time.perf_counter()
    sc.pp.highly_variable_genes(clustering, flavor="seurat", n_top_genes=n_hvg)
    hvg_seconds = time.perf_counter() - hvg_started
    if int(clustering.var["highly_variable"].sum()) < 2:
        raise ValueError(f"{data.sample}: too few highly variable genes for Leiden clustering.")


    n_pcs = min(
        args.n_pcs,
        int(clustering.var["highly_variable"].sum()) - 1,
        clustering.n_obs - 1,
    )
    if n_pcs < 2:
        raise ValueError(f"{data.sample}: too few bins/features for sparse PCA.")
    pca_started = time.perf_counter()
    sc.pp.pca(
        clustering,
        n_comps=n_pcs,
        use_highly_variable=True,
        zero_center=False,
    )
    pca_seconds = time.perf_counter() - pca_started
    graph_started = time.perf_counter()
    sc.pp.neighbors(clustering, n_neighbors=args.n_neighbors, n_pcs=clustering.obsm["X_pca"].shape[1])
    sc.tl.leiden(
        clustering,
        resolution=args.leiden_resolution,
        key_added="leiden_mp",
        random_state=args.seed,
    )
    graph_leiden_seconds = time.perf_counter() - graph_started
    marker_started = time.perf_counter()
    sc.tl.rank_genes_groups(
        clustering,
        groupby="leiden_mp",
        method="wilcoxon",
        n_genes=args.top_genes,
        pts=False,
    )
    programs: list[Program] = []
    for cluster in sorted(clustering.obs["leiden_mp"].astype(str).unique()):
        markers = sc.get.rank_genes_groups_df(clustering, group=cluster)
        markers = markers[(markers["pvals"] < 0.005) & (markers["scores"] > 0)].head(args.top_genes)
        if len(markers) < args.top_genes:
            logging.warning(
                "%s Leiden cluster %s has only %d valid markers; it is not used as a 50-gene program.",
                data.sample, cluster, len(markers),
            )
            continue
        genes = tuple(markers["names"].astype(str))
        weights = dict(zip(genes, markers["scores"].astype(float)))
        programs.append(Program(
            f"{data.sample}|leiden|c{cluster}", "leiden", data.sample,
            genes, weights, cluster=cluster,
        ))
    marker_seconds = time.perf_counter() - marker_started
    assignments = pd.DataFrame({
        "barcode": clustering.obs_names.astype(str),
        "leiden_cluster": clustering.obs["leiden_mp"].astype(str).to_numpy(),
    })
    timing = {
        "leiden_hvg_seconds": hvg_seconds,
        "leiden_pca_seconds": pca_seconds,
        "leiden_graph_and_cluster_seconds": graph_leiden_seconds,
        "leiden_marker_seconds": marker_seconds,
        "leiden_total_seconds": time.perf_counter() - started,
        "leiden_n_clusters": int(assignments["leiden_cluster"].nunique()),
    }
    logging.info(
        "%s Leiden: %.1fs total (HVG %.1fs, PCA %.1fs, graph/cluster %.1fs, markers %.1fs).",
        data.sample, timing["leiden_total_seconds"], hvg_seconds, pca_seconds,
        graph_leiden_seconds, marker_seconds,
    )
    return programs, assignments, timing


def programs_to_frame(programs: Sequence[Program]) -> Any:
    records: list[dict[str, Any]] = []
    for program in programs:
        for gene_rank, gene in enumerate(program.genes, start=1):
            records.append({
                "program_id": program.program_id,
                "source": program.source,
                "sample": program.sample,
                "rank": program.rank,
                "factor": program.factor,
                "cluster": program.cluster,
                "gene": gene,
                "gene_rank": gene_rank,
                "weight": program.weights.get(gene, 0.0),
            })
    return pd.DataFrame.from_records(records)


def programs_from_frame(frame: Any) -> list[Program]:
    programs: list[Program] = []
    for program_id, group in frame.groupby("program_id", sort=True):
        group = group.sort_values("gene_rank")
        first = group.iloc[0]
        genes = tuple(group["gene"].astype(str))
        weights = dict(zip(genes, group["weight"].astype(float)))
        programs.append(Program(
            str(program_id), str(first["source"]), str(first["sample"]), genes, weights,
            rank=None if pd.isna(first["rank"]) else int(first["rank"]),
            factor=None if pd.isna(first["factor"]) else int(first["factor"]),
            cluster=None if pd.isna(first["cluster"]) else str(first["cluster"]),
        ))
    return programs


def overlap(left: Program | Sequence[str], right: Program | Sequence[str]) -> int:
    left_genes = left.genes if isinstance(left, Program) else left
    right_genes = right.genes if isinstance(right, Program) else right
    return len(set(left_genes).intersection(right_genes))


def select_robust_nmf_programs(
    programs: Sequence[Program],
    intra_min: int = 35,
    intra_max: int = 10,
    inter_min: int = 10,
) -> list[Program]:
    'Port the robust_nmf_programs logic from Module1_MP.R.'

    by_sample: dict[str, list[Program]] = {}
    for program in programs:
        by_sample.setdefault(program.sample, []).append(program)
    recurrent: list[Program] = []
    for sample_programs in by_sample.values():
        for program in sample_programs:
            others = [other for other in sample_programs if other.program_id != program.program_id]
            if others and max(overlap(program, other) for other in others) >= intra_min:
                recurrent.append(program)

    selected: list[Program] = []
    by_sample_recurrent: dict[str, list[Program]] = {}
    for program in recurrent:
        by_sample_recurrent.setdefault(program.sample, []).append(program)
    for sample, candidates in sorted(by_sample_recurrent.items()):
        cross_score: dict[str, int] = {}
        for program in candidates:
            other_samples = [other for other in recurrent if other.sample != sample]
            cross_score[program.program_id] = max(
                (overlap(program, other) for other in other_samples), default=0
            )
        ordered = sorted(
            (program for program in candidates if cross_score[program.program_id] >= inter_min),
            key=lambda program: (-cross_score[program.program_id], program.program_id),
        )
        retained: list[Program] = []
        for program in ordered:
            if all(overlap(program, previous) <= intra_max for previous in retained):
                retained.append(program)
        selected.extend(retained)
    return selected


def consensus_genes(programs: Sequence[Program], top_genes: int) -> tuple[tuple[str, ...], dict[str, int], dict[str, float]]:
    'Rank genes by frequency, then largest source-program weight, then name.'

    frequency = Counter(gene for program in programs for gene in program.genes)
    max_weight: dict[str, float] = {}
    for program in programs:
        for gene in program.genes:
            max_weight[gene] = max(max_weight.get(gene, float("-inf")), program.weights.get(gene, 0.0))
    genes = tuple(sorted(
        frequency,
        key=lambda gene: (-frequency[gene], -max_weight[gene], gene),
    )[:top_genes])
    return genes, dict(frequency), max_weight


def build_consensus_mps(
    programs: Sequence[Program],
    top_genes: int,
    min_intersect: int = 12,
    min_group_size: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    'Build iterative consensus MPs using the founder/extension strategy in Module1.'

    remaining = {program.program_id: program for program in programs}
    clusters: list[dict[str, Any]] = []
    membership: list[dict[str, Any]] = []
    while remaining:
        neighbour_count = {
            program_id: sum(
                overlap(program, other) >= min_intersect
                for other_id, other in remaining.items() if other_id != program_id
            )
            for program_id, program in remaining.items()
        }
        founder_id, founder_neighbours = sorted(
            neighbour_count.items(), key=lambda item: (-item[1], item[0])
        )[0]
        if founder_neighbours <= min_group_size:
            break
        cluster_programs = [remaining.pop(founder_id)]
        mp_genes = cluster_programs[0].genes
        while remaining:
            candidate_id, candidate_overlap = sorted(
                ((program_id, overlap(program.genes, mp_genes)) for program_id, program in remaining.items()),
                key=lambda item: (-item[1], item[0]),
            )[0]
            if candidate_overlap < min_intersect:
                break
            cluster_programs.append(remaining.pop(candidate_id))
            mp_genes, _, _ = consensus_genes(cluster_programs, top_genes)
        mp_id = f"MP_{len(clusters) + 1:02d}"
        genes, frequency, max_weight = consensus_genes(cluster_programs, top_genes)
        clusters.append({
            "mp_id": mp_id,
            "genes": genes,
            "frequency": frequency,
            "max_weight": max_weight,
            "n_programs": len(cluster_programs),
            "n_samples": len({program.sample for program in cluster_programs}),
        })
        for program in cluster_programs:
            membership.append({
                "mp_id": mp_id,
                "program_id": program.program_id,
                "source": program.source,
                "sample": program.sample,
            })
    return clusters, membership


def write_csv(frame: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def normalise_score_table_for_export(frame: Any) -> Any:
    'Ensure position metadata has stable Arrow-compatible dtypes.'

    output = frame.copy()
    for column in POSITION_NUMERIC_COLUMNS:
        if column in output.columns:
            output[column] = pd.to_numeric(output[column], errors="coerce").astype("float64")
    for column in ["sample", "barcode", "max_mp"]:
        if column in output.columns:
            output[column] = output[column].astype("string")
    return output


def write_score_table(frame: Any, path_stem: Path) -> Path:
    'Use parquet when available; keep CSV gzip as a portable fallback.'

    frame = normalise_score_table_for_export(frame)
    path = path_stem.with_suffix(".parquet")
    try:
        frame.to_parquet(path, index=False)
        return path
    except Exception as exc:


        recoverable = isinstance(exc, (ImportError, ModuleNotFoundError, TypeError, ValueError))
        recoverable = recoverable or exc.__class__.__module__.startswith("pyarrow")
        if not recoverable:
            raise
        logging.warning("Could not write Parquet score table %s (%r); writing CSV gzip instead.", path, exc)
        path.unlink(missing_ok=True)
        csv_path = path_stem.with_suffix(".csv.gz")
        frame.to_csv(csv_path, index=False, compression="gzip")
        return csv_path


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def process_sample(sample_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    'Run both program branches for one sample and persist resumable artefacts.'

    sample_dir_out = args.out_dir / "per_sample" / sample_dir.name
    sample_dir_out.mkdir(parents=True, exist_ok=True)
    total_started = time.perf_counter()
    preprocess_started = time.perf_counter()
    data = read_and_preprocess_sample(sample_dir, args)
    preprocess_seconds = time.perf_counter() - preprocess_started
    nmf_programs, nmf_metrics, nmf_timing = run_nmf_programs(data, args)
    leiden_programs, assignments, leiden_timing = run_leiden_programs(data, args)
    all_programs = nmf_programs + leiden_programs
    write_started = time.perf_counter()
    write_csv(programs_to_frame(all_programs), sample_dir_out / "programs.csv")
    write_csv(pd.DataFrame(nmf_metrics), sample_dir_out / "nmf_fit_metrics.csv")
    write_csv(assignments, sample_dir_out / "leiden_assignments.csv")
    write_json(data.qc, sample_dir_out / "qc.json")
    timings = {
        "sample": data.sample,
        "preprocess_seconds": preprocess_seconds,
        **nmf_timing,
        **leiden_timing,
        "write_seconds": time.perf_counter() - write_started,
    }
    timings["total_seconds"] = time.perf_counter() - total_started
    write_json(timings, sample_dir_out / "timings.json")
    status = {
        "complete": True,
        "sample": data.sample,
        "n_nmf_programs": len(nmf_programs),
        "n_leiden_programs": len(leiden_programs),
        "total_seconds": timings["total_seconds"],
    }
    write_json(status, sample_dir_out / "status.json")
    logging.info("%s complete in %.1fs.", data.sample, timings["total_seconds"])
    return {**data.qc, **status, **nmf_timing, **leiden_timing, "status": "complete", "error": ""}


def completed_sample_record(sample_dir: Path, out_dir: Path) -> dict[str, Any] | None:
    sample_out = out_dir / "per_sample" / sample_dir.name
    status_path = sample_out / "status.json"
    programs_path = sample_out / "programs.csv"
    qc_path = sample_out / "qc.json"
    timing_path = sample_out / "timings.json"
    if not (status_path.is_file() and programs_path.is_file() and qc_path.is_file()):
        return None
    with status_path.open() as handle:
        status = json.load(handle)
    if not status.get("complete"):
        return None
    with qc_path.open() as handle:
        qc = json.load(handle)
    timings = {}
    if timing_path.is_file():
        with timing_path.open() as handle:
            timings = json.load(handle)
    return {**qc, **status, **timings, "status": "resumed", "error": ""}


def load_all_programs(samples: Sequence[Path], out_dir: Path) -> list[Program]:
    frames = []
    for sample_dir in samples:
        path = out_dir / "per_sample" / sample_dir.name / "programs.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed program file: {path}")
        frames.append(pd.read_csv(path))
    return programs_from_frame(pd.concat(frames, ignore_index=True))


def overlap_matrices(programs: Sequence[Program]) -> tuple[Any, Any]:
    names = [program.program_id for program in programs]
    counts = np.zeros((len(programs), len(programs)), dtype=int)
    for i, left in enumerate(programs):
        for j in range(i, len(programs)):
            value = overlap(left, programs[j])
            counts[i, j] = counts[j, i] = value
    jaccard = np.zeros_like(counts, dtype=float)
    for i, left in enumerate(programs):
        for j, right in enumerate(programs):
            union = len(set(left.genes).union(right.genes))
            jaccard[i, j] = counts[i, j] / union if union else 0.0
    return pd.DataFrame(counts, index=names, columns=names), pd.DataFrame(jaccard, index=names, columns=names)


def save_consensus(
    clusters: Sequence[dict[str, Any]],
    membership: Sequence[dict[str, Any]],
    programs: Sequence[Program],
    args: argparse.Namespace,
) -> None:
    consensus_dir = args.out_dir / "consensus"
    gene_rows: list[dict[str, Any]] = []
    for cluster in clusters:
        for gene_rank, gene in enumerate(cluster["genes"], start=1):
            gene_rows.append({
                "mp_id": cluster["mp_id"],
                "gene": gene,
                "gene_rank": gene_rank,
                "program_frequency": cluster["frequency"][gene],
                "max_source_weight": cluster["max_weight"][gene],
                "n_programs": cluster["n_programs"],
                "n_samples": cluster["n_samples"],
            })
    write_csv(pd.DataFrame(gene_rows), consensus_dir / "mp_genes.csv")
    write_csv(pd.DataFrame(membership), consensus_dir / "mp_program_membership.csv")
    counts, jaccard = overlap_matrices(programs)
    counts.to_csv(consensus_dir / "program_overlap_counts.csv")
    jaccard.to_csv(consensus_dir / "program_jaccard.csv")
    write_json({
        "score_definition": (
            "Mean log2(1 + CPM/10) expression after per-gene centering within each "
            "sample; scores use available MP genes only and require >=50% coverage."
        ),
        "n_consensus_mps": len(clusters),
        "n_programs_input": len(programs),
        "parameters": serialisable_args(args),
    }, consensus_dir / "metadata.json")


def serialisable_args(args: argparse.Namespace) -> dict[str, Any]:
    result = {}
    for key, value in vars(args).items():
        result[key] = str(value) if isinstance(value, Path) else value
    return result


def score_mps(
    data: SampleData,
    clusters: Sequence[dict[str, Any]],
    min_signature_coverage: float = 0.5,
) -> Any:
    'Score MPs as mean gene-centred log expression without creating a dense GxN matrix.'

    if not 0 < min_signature_coverage <= 1:
        raise ValueError("min_signature_coverage must be in (0, 1].")

    gene_index = {str(gene): index for index, gene in enumerate(data.genes)}
    gene_means = np.asarray(data.log_expression.mean(axis=0)).ravel()
    scores = np.full((data.log_expression.shape[0], len(clusters)), np.nan, dtype=np.float32)
    names: list[str] = []
    for column, cluster in enumerate(clusters):
        names.append(cluster["mp_id"])
        present = [gene_index[gene] for gene in cluster["genes"] if gene in gene_index]
        min_present = int(math.ceil(len(cluster["genes"]) * min_signature_coverage))
        if len(present) < min_present:
            continue
        total = np.asarray(data.log_expression[:, present].sum(axis=1)).ravel()
        scores[:, column] = (total - gene_means[present].sum()) / len(present)

    table = data.positions.copy()
    table.insert(0, "barcode", data.barcodes.astype(str))
    table.insert(0, "sample", data.sample)
    for column, name in enumerate(names):
        table[name] = scores[:, column]
    finite = np.isfinite(scores)
    labels = np.full(scores.shape[0], "unassigned", dtype=object)
    if scores.shape[1]:
        valid_rows = finite.any(axis=1)
        labels[valid_rows] = np.asarray(names, dtype=object)[np.nanargmax(scores[valid_rows], axis=1)]
    table["max_mp"] = labels
    return table


def coordinate_columns(table: Any) -> tuple[str, str] | None:
    candidates = [
        ("pxl_col_in_fullres", "pxl_row_in_fullres"),
        ("array_col", "array_row"),
    ]
    for x, y in candidates:
        if x in table.columns and y in table.columns and table[[x, y]].notna().all(axis=None):
            return x, y
    return None


def plot_sample_maps(score_table: Any, clusters: Sequence[dict[str, Any]], args: argparse.Namespace) -> None:
    coordinates = coordinate_columns(score_table)
    if coordinates is None:
        logging.warning("%s: no usable coordinates; spatial figures skipped.", score_table["sample"].iat[0])
        return
    x, y = coordinates
    sample = score_table["sample"].iat[0]
    figure_dir = args.out_dir / "figures" / sample
    figure_dir.mkdir(parents=True, exist_ok=True)
    x_values, y_values = score_table[x].to_numpy(), score_table[y].to_numpy()

    labels = sorted(score_table["max_mp"].astype(str).unique())
    palette = plt.get_cmap("tab20", max(1, len(labels)))
    fig, ax = plt.subplots(figsize=(7, 7))
    for index, label in enumerate(labels):
        mask = score_table["max_mp"].astype(str).eq(label).to_numpy()
        ax.scatter(x_values[mask], y_values[mask], s=1, color=palette(index), label=label, rasterized=True)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(f"{sample}: maximum MP")
    ax.legend(markerscale=5, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(figure_dir / "max_mp.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    with PdfPages(figure_dir / "mp_scores.pdf") as pdf:
        mp_names = [cluster["mp_id"] for cluster in clusters]
        for start in range(0, len(mp_names), 12):
            page_names = mp_names[start:start + 12]
            fig, axes = plt.subplots(3, 4, figsize=(13, 10), squeeze=False)
            for ax, mp_name in zip(axes.ravel(), page_names):
                values = score_table[mp_name].to_numpy(dtype=float)
                finite = np.isfinite(values)
                if finite.any():
                    low, high = np.quantile(values[finite], [0.01, 0.99])
                    if low == high:
                        high = low + 1e-6
                    image = ax.scatter(x_values[finite], y_values[finite], c=values[finite], s=1,
                                       cmap="viridis", vmin=low, vmax=high, rasterized=True)
                    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
                ax.invert_yaxis()
                ax.set_aspect("equal")
                ax.set_title(mp_name)
                ax.set_xticks([])
                ax.set_yticks([])
            for ax in axes.ravel()[len(page_names):]:
                ax.axis("off")
            fig.suptitle(sample)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def score_and_plot_all_samples(
    samples: Sequence[Path], clusters: Sequence[dict[str, Any]], args: argparse.Namespace
) -> Any:
    composition_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    for index, sample_dir in enumerate(samples, start=1):
        logging.info("[%d/%d] Scoring MPs: %s", index, len(samples), sample_dir.name)
        total_started = time.perf_counter()
        preprocess_started = time.perf_counter()
        data = read_and_preprocess_sample(sample_dir, args)
        preprocess_seconds = time.perf_counter() - preprocess_started
        score_started = time.perf_counter()
        table = score_mps(data, clusters)
        score_seconds = time.perf_counter() - score_started
        write_started = time.perf_counter()
        output_path = write_score_table(table, args.out_dir / "scores" / sample_dir.name)
        write_seconds = time.perf_counter() - write_started
        plot_seconds = 0.0
        if not args.skip_plots:
            plot_started = time.perf_counter()
            plot_sample_maps(table, clusters, args)
            plot_seconds = time.perf_counter() - plot_started
        total_seconds = time.perf_counter() - total_started
        timing_rows.append({
            "sample": sample_dir.name,
            "preprocess_seconds": preprocess_seconds,
            "score_seconds": score_seconds,
            "write_seconds": write_seconds,
            "plot_seconds": plot_seconds,
            "total_seconds": total_seconds,
            "n_bins": data.log_expression.shape[0],
            "n_genes": data.log_expression.shape[1],
            "skip_plots": args.skip_plots,
        })
        logging.info(
            "%s MP scoring: %.1fs total (preprocess %.1fs, score %.1fs, write %.1fs, plot %.1fs).",
            sample_dir.name, total_seconds, preprocess_seconds, score_seconds, write_seconds, plot_seconds,
        )
        frequencies = table["max_mp"].value_counts(normalize=True)
        for mp_id, fraction in frequencies.items():
            composition_rows.append({"sample": sample_dir.name, "mp_id": mp_id, "fraction_bins": float(fraction),
                                     "score_path": str(output_path)})
    composition = pd.DataFrame(composition_rows)
    write_csv(composition, args.out_dir / "consensus" / "sample_mp_composition.csv")
    write_csv(pd.DataFrame(timing_rows), args.out_dir / "consensus" / "score_timings.csv")
    return composition


def plot_composition_heatmap(composition: Any, args: argparse.Namespace) -> None:
    if composition.empty:
        return
    matrix = composition.pivot_table(index="sample", columns="mp_id", values="fraction_bins", fill_value=0.0)
    fig, ax = plt.subplots(figsize=(max(8, matrix.shape[1] * 0.45), max(6, matrix.shape[0] * 0.16)))
    image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="magma")
    ax.set_xticks(np.arange(matrix.shape[1]), matrix.columns, rotation=90)
    ax.set_yticks(np.arange(matrix.shape[0]), matrix.index, fontsize=6)
    ax.set_title("Fraction of bins assigned to each MP")
    fig.colorbar(image, ax=ax, label="fraction of QC-passing bins")
    fig.tight_layout()
    fig.savefig(args.out_dir / "figures" / "sample_mp_composition_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_thread_environment(args)
    load_dependencies()
    samples = discover_samples(args.input_root, args.sample)
    validate_samples(samples, args)
    setup_output_dir(args)
    setup_logging(args.out_dir)
    logging.info("Discovered %d samples at %s", len(samples), args.input_root)
    logging.info(
        "Thread configuration: %d total thread(s), %d requested parallel NMF run(s), skip_plots=%s.",
        args.threads, args.nmf_parallel_runs, args.skip_plots,
    )
    write_json(serialisable_args(args), args.out_dir / "run_parameters.json")

    manifest_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for index, sample_dir in enumerate(samples, start=1):
        logging.info("[%d/%d] Programs: %s", index, len(samples), sample_dir.name)
        resumed = completed_sample_record(sample_dir, args.out_dir) if args.resume else None
        if resumed is not None:
            manifest_rows.append(resumed)
            continue
        try:
            manifest_rows.append(process_sample(sample_dir, args))
        except Exception as exc:
            logging.exception("Sample failed: %s", sample_dir.name)
            failures.append(sample_dir.name)
            manifest_rows.append({"sample": sample_dir.name, "status": "failed", "error": repr(exc)})
    manifest = pd.DataFrame(manifest_rows)
    write_csv(manifest, args.out_dir / "manifest.csv")
    if failures:
        raise RuntimeError(
            "Per-sample analysis failed; consensus MPs were not built. Failed samples: "
            + ", ".join(failures)
        )

    all_programs = load_all_programs(samples, args.out_dir)
    nmf_programs = [program for program in all_programs if program.source == "nmf"]
    leiden_programs = [program for program in all_programs if program.source == "leiden"]
    robust_nmf = select_robust_nmf_programs(nmf_programs)
    write_csv(programs_to_frame(robust_nmf), args.out_dir / "consensus" / "robust_nmf_programs.csv")
    combined = robust_nmf + leiden_programs
    if not combined:
        raise RuntimeError("No robust NMF or Leiden programs are available for MP construction.")
    clusters, membership = build_consensus_mps(combined, args.top_genes)
    if not clusters:
        raise RuntimeError("No consensus MP passed the founder and overlap thresholds.")
    save_consensus(clusters, membership, combined, args)
    composition = score_and_plot_all_samples(samples, clusters, args)
    if not args.skip_plots:
        plot_composition_heatmap(composition, args)
    logging.info("Completed %d consensus MPs from %d programs.", len(clusters), len(combined))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logging.error("Run failed: %s", exc)
        raise
