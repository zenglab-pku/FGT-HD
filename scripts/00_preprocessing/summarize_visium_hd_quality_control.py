# Figures: Extended Data Fig. 1a-e
# Summarize per-bin and per-slide QC across Visium HD samples.

from __future__ import annotations

import argparse
import gzip
import logging
from pathlib import Path
from typing import Iterable


DEFAULT_INPUT_ROOT = Path("data/visium_hd")
DEFAULT_OUT_DIR = Path("data/QC")
DEFAULT_BIN_SIZE = "square_008um"
PER_BIN_COLUMNS = [
    "sample",
    "barcode",
    "total_umis",
    "detected_genes",
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
]
QUANTILES = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
np = None
pd = None
sc = None
sparse = None


def load_dependencies() -> None:
    'Import analysis dependencies after argparse has handled --help.'
    global np, pd, sc, sparse

    try:
        import numpy as np_import
        import pandas as pd_import
        import scanpy as sc_import
        from scipy import sparse as sparse_import
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing required Python dependency: "
            f"{exc.name}. Please run this script in the Visium HD analysis "
            "environment with numpy, pandas, scipy, and scanpy installed."
        ) from exc

    np = np_import
    pd = pd_import
    sc = sc_import
    sparse = sparse_import


class PerBinWriter:
    'Stream per-bin QC tables to one output file without retaining all rows.'

    def __init__(self, out_dir: Path, overwrite: bool, requested_format: str = "auto"):
        self.out_dir = out_dir
        self.overwrite = overwrite
        self.requested_format = requested_format
        self.format = ""
        self.path: Path | None = None
        self._pq_writer = None
        self._header_written = False
        self._pa = None
        self._pq = None
        self._schema = None
        self._init_writer()

    def _init_writer(self) -> None:
        if self.requested_format not in {"auto", "parquet", "csv.gz"}:
            raise ValueError(f"Unsupported per-bin output format: {self.requested_format}")

        parquet_path = self.out_dir / "per_bin_qc.parquet"
        csv_path = self.out_dir / "per_bin_qc.csv.gz"
        existing_outputs = [path for path in [parquet_path, csv_path] if path.exists()]
        if existing_outputs and not self.overwrite:
            existing = ", ".join(str(path) for path in existing_outputs)
            raise FileExistsError(
                "Per-bin output exists and --overwrite was not set: " + existing
            )
        for path in existing_outputs:
            path.unlink()

        if self.requested_format in {"auto", "parquet"}:
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq

                self._pa = pa
                self._pq = pq
                self.format = "parquet"
                self.path = parquet_path
                self._schema = pa.schema(
                    [
                        pa.field("sample", pa.string()),
                        pa.field("barcode", pa.string()),
                        pa.field("total_umis", pa.float64()),
                        pa.field("detected_genes", pa.int64()),
                        pa.field("in_tissue", pa.float64()),
                        pa.field("array_row", pa.float64()),
                        pa.field("array_col", pa.float64()),
                        pa.field("pxl_row_in_fullres", pa.float64()),
                        pa.field("pxl_col_in_fullres", pa.float64()),
                    ]
                )
                logging.info("Writing full per-bin QC as parquet: %s", self.path)
                return
            except ImportError:
                if self.requested_format == "parquet":
                    raise
                logging.warning("pyarrow is not available; falling back to CSV gzip.")

        self.format = "csv.gz"
        self.path = csv_path
        logging.info("Writing full per-bin QC as CSV gzip: %s", self.path)

    def write(self, df: pd.DataFrame) -> None:
        df = df.loc[:, PER_BIN_COLUMNS].copy()
        df["sample"] = df["sample"].astype("string")
        df["barcode"] = df["barcode"].astype("string")
        df["total_umis"] = pd.to_numeric(df["total_umis"], errors="coerce").astype(
            "float64"
        )
        df["detected_genes"] = pd.to_numeric(
            df["detected_genes"], errors="coerce"
        ).fillna(0).astype("int64")
        for column in [
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        ]:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")

        if self.format == "parquet":
            table = self._pa.Table.from_pandas(
                df,
                schema=self._schema,
                preserve_index=False,
            )
            if self._pq_writer is None:
                self._pq_writer = self._pq.ParquetWriter(self.path, table.schema)
            self._pq_writer.write_table(table)
            return

        mode = "at" if self._header_written else "wt"
        with gzip.open(self.path, mode) as handle:
            df.to_csv(handle, index=False, header=not self._header_written)
        self._header_written = True

    def close(self) -> None:
        if self._pq_writer is not None:
            self._pq_writer.close()
            self._pq_writer = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute complete 8 um bin-level and sample-level Visium HD QC."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bin-size", default=DEFAULT_BIN_SIZE)
    parser.add_argument(
        "--per-bin-format",
        choices=["auto", "parquet", "csv.gz"],
        default="auto",
        help="Per-bin output format. auto uses parquet if pyarrow is installed.",
    )
    parser.add_argument("--low-umi-threshold", type=float, default=20.0)
    parser.add_argument("--low-gene-threshold", type=float, default=5.0)
    parser.add_argument(
        "--sample",
        action="append",
        default=None,
        help="Optional sample name to process. Can be supplied multiple times.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def setup_logging(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "qc_run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w"),
        ],
    )


def prepare_output_path(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists and --overwrite was not set: {path}")


def discover_samples(input_root: Path, requested_samples: Iterable[str] | None) -> list[Path]:
    if not input_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")
    if not input_root.is_dir():
        raise NotADirectoryError(f"Input root is not a directory: {input_root}")

    sample_dirs = [
        path
        for path in sorted(input_root.iterdir())
        if path.is_dir() and not path.name.endswith("_backup")
    ]

    if requested_samples:
        requested = set(requested_samples)
        sample_dirs = [path for path in sample_dirs if path.name in requested]
        missing = sorted(requested - {path.name for path in sample_dirs})
        if missing:
            raise FileNotFoundError(
                "Requested sample directories were not found under input root: "
                + ", ".join(missing)
            )

    return sample_dirs


def read_spatial_positions(spatial_dir: Path) -> pd.DataFrame | None:
    parquet_path = spatial_dir / "tissue_positions.parquet"
    csv_path = spatial_dir / "tissue_positions_list.csv"

    if parquet_path.exists():
        positions = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        positions = pd.read_csv(csv_path, header=None)
        if positions.shape[1] < 6:
            raise ValueError(f"Unexpected tissue_positions_list.csv shape: {positions.shape}")
        positions = positions.iloc[:, :6]
        positions.columns = [
            "barcode",
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        ]
    else:
        return None

    positions = positions.rename(
        columns={
            "pxl_col_in_fullres": "pxl_col_in_fullres",
            "pxl_row_in_fullres": "pxl_row_in_fullres",
        }
    )

    required = {"barcode"}
    missing = required - set(positions.columns)
    if missing:
        raise ValueError(
            f"Missing required spatial column(s): {sorted(missing)} in {spatial_dir}"
        )

    keep_columns = [
        column
        for column in [
            "barcode",
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        ]
        if column in positions.columns
    ]
    return positions.loc[:, keep_columns].drop_duplicates("barcode")


def ensure_csr(matrix) -> sparse.csr_matrix:
    if sparse.issparse(matrix):
        return matrix.tocsr()
    return sparse.csr_matrix(matrix)


def quantile_summary(values: np.ndarray, prefix: str) -> dict[str, float]:
    summary = {}
    if values.size == 0:
        for q in QUANTILES:
            summary[f"{prefix}_p{int(q * 100):02d}"] = np.nan
        return summary

    quantiles = np.quantile(values, QUANTILES)
    for q, value in zip(QUANTILES, quantiles):
        summary[f"{prefix}_p{int(q * 100):02d}"] = float(value)
    return summary


def vector_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    if values.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_sd": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
        }

    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_sd": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


def compute_sample_qc(
    sample_dir: Path,
    bin_size: str,
    low_umi_threshold: float,
    low_gene_threshold: float,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame | None, dict[str, Path]]:
    sample = sample_dir.name
    outs_dir = sample_dir / "outs"
    bin_dir = outs_dir / "binned_outputs" / bin_size
    matrix_path = bin_dir / "filtered_feature_bc_matrix.h5"
    spatial_dir = bin_dir / "spatial"
    metrics_path = outs_dir / "metrics_summary.csv"

    if not matrix_path.exists():
        raise FileNotFoundError(f"Missing matrix file: {matrix_path}")

    adata = sc.read_10x_h5(matrix_path)
    adata.var_names_make_unique()
    matrix = ensure_csr(adata.X)

    total_umis = np.asarray(matrix.sum(axis=1)).ravel()
    detected_genes = np.asarray(matrix.getnnz(axis=1)).ravel()

    per_bin = pd.DataFrame(
        {
            "sample": sample,
            "barcode": adata.obs_names.astype(str).to_numpy(),
            "total_umis": total_umis,
            "detected_genes": detected_genes,
        }
    )

    positions = None
    spatial_position_status = "not_found"
    if spatial_dir.exists():
        try:
            positions = read_spatial_positions(spatial_dir)
            spatial_position_status = "loaded" if positions is not None else "not_found"
        except Exception as exc:
            spatial_position_status = f"failed: {repr(exc)}"
            logging.warning(
                "Could not read optional spatial positions for sample %s: %r",
                sample,
                exc,
            )
    if positions is not None:
        per_bin = per_bin.merge(positions, on="barcode", how="left")

    for column in PER_BIN_COLUMNS:
        if column not in per_bin.columns:
            per_bin[column] = pd.NA
    per_bin = per_bin.loc[:, PER_BIN_COLUMNS]

    summary = {
        "sample": sample,
        "n_bins_from_matrix": int(per_bin.shape[0]),
        "total_umis_from_matrix": float(total_umis.sum()),
        "total_genes_detected_from_matrix": int(np.count_nonzero(np.asarray(matrix.sum(axis=0)).ravel())),
        "pct_bins_low_umi": float(np.mean(total_umis < low_umi_threshold) * 100.0)
        if total_umis.size
        else np.nan,
        "pct_bins_low_gene": float(np.mean(detected_genes < low_gene_threshold) * 100.0)
        if detected_genes.size
        else np.nan,
        "low_umi_threshold": low_umi_threshold,
        "low_gene_threshold": low_gene_threshold,
        "spatial_position_status": spatial_position_status,
    }

    umi_p99 = float(np.quantile(total_umis, 0.99)) if total_umis.size else np.nan
    gene_p99 = float(np.quantile(detected_genes, 0.99)) if detected_genes.size else np.nan
    summary["umi_p99_threshold"] = umi_p99
    summary["gene_p99_threshold"] = gene_p99
    summary["pct_bins_high_umi"] = (
        float(np.mean(total_umis > umi_p99) * 100.0) if total_umis.size else np.nan
    )
    summary["pct_bins_high_gene"] = (
        float(np.mean(detected_genes > gene_p99) * 100.0)
        if detected_genes.size
        else np.nan
    )

    if "in_tissue" in per_bin.columns:
        in_tissue = pd.to_numeric(per_bin["in_tissue"], errors="coerce")
        summary["n_bins_in_tissue_spatial"] = int((in_tissue == 1).sum())
        summary["pct_bins_in_tissue_spatial"] = float((in_tissue == 1).mean() * 100.0)

    summary.update(vector_stats(total_umis, "umis_per_bin"))
    summary.update(vector_stats(detected_genes, "genes_per_bin"))
    summary.update(quantile_summary(total_umis, "umis_per_bin"))
    summary.update(quantile_summary(detected_genes, "genes_per_bin"))

    metrics = None
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        metrics.insert(0, "sample", sample)
        metrics.insert(1, "sample_path", str(sample_dir))

    paths = {
        "matrix_path": matrix_path,
        "metrics_path": metrics_path,
        "bin_dir": bin_dir,
    }
    return per_bin, summary, metrics, paths


def write_tables(
    out_dir: Path,
    sample_summaries: list[dict[str, object]],
    metrics_tables: list[pd.DataFrame],
    manifest_rows: list[dict[str, object]],
    overwrite: bool,
) -> None:
    summary_path = out_dir / "sample_qc_summary.csv"
    metrics_path = out_dir / "metrics_summary_merged.csv"
    combined_path = out_dir / "sample_qc_combined.csv"
    manifest_path = out_dir / "sample_manifest.csv"

    for path in [summary_path, metrics_path, combined_path, manifest_path]:
        prepare_output_path(path, overwrite)

    summary_df = pd.DataFrame(sample_summaries)
    summary_df.to_csv(summary_path, index=False)
    logging.info("Wrote sample QC summary: %s", summary_path)

    if metrics_tables:
        metrics_df = pd.concat(metrics_tables, ignore_index=True, sort=False)
    else:
        metrics_df = pd.DataFrame()
    metrics_df.to_csv(metrics_path, index=False)
    logging.info("Wrote merged metrics summary: %s", metrics_path)

    if not summary_df.empty and not metrics_df.empty:
        combined_df = summary_df.merge(metrics_df, on="sample", how="left")
    else:
        combined_df = summary_df.copy()
    combined_df.to_csv(combined_path, index=False)
    logging.info("Wrote combined sample QC table: %s", combined_path)

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_path, index=False)
    logging.info("Wrote sample manifest: %s", manifest_path)


def check_table_outputs(out_dir: Path, overwrite: bool) -> None:
    for filename in [
        "sample_qc_summary.csv",
        "metrics_summary_merged.csv",
        "sample_qc_combined.csv",
        "sample_manifest.csv",
    ]:
        prepare_output_path(out_dir / filename, overwrite)


def main() -> None:
    args = parse_args()
    setup_logging(args.out_dir)
    load_dependencies()
    check_table_outputs(args.out_dir, args.overwrite)

    sample_dirs = discover_samples(args.input_root, args.sample)
    logging.info(
        "Found %d non-backup sample directories under %s",
        len(sample_dirs),
        args.input_root,
    )

    per_bin_writer = PerBinWriter(
        out_dir=args.out_dir,
        overwrite=args.overwrite,
        requested_format=args.per_bin_format,
    )
    sample_summaries: list[dict[str, object]] = []
    metrics_tables: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, object]] = []

    try:
        for i, sample_dir in enumerate(sample_dirs, start=1):
            sample = sample_dir.name
            outs_dir = sample_dir / "outs"
            bin_dir = outs_dir / "binned_outputs" / args.bin_size
            matrix_path = bin_dir / "filtered_feature_bc_matrix.h5"
            metrics_path = outs_dir / "metrics_summary.csv"
            logging.info("[%d/%d] Processing sample: %s", i, len(sample_dirs), sample)

            manifest = {
                "sample": sample,
                "sample_path": str(sample_dir),
                "matrix_path": str(matrix_path),
                "metrics_path": str(metrics_path),
                "status": "success",
                "error_message": "",
            }

            try:
                per_bin, summary, metrics, _paths = compute_sample_qc(
                    sample_dir=sample_dir,
                    bin_size=args.bin_size,
                    low_umi_threshold=args.low_umi_threshold,
                    low_gene_threshold=args.low_gene_threshold,
                )
                per_bin_writer.write(per_bin)
                sample_summaries.append(summary)
                if metrics is not None:
                    metrics_tables.append(metrics)
                else:
                    manifest["error_message"] = "metrics_summary.csv not found"
                    logging.warning("metrics_summary.csv not found for sample: %s", sample)

                logging.info(
                    "Finished %s: bins=%d, total_umis=%.0f, genes=%d",
                    sample,
                    summary["n_bins_from_matrix"],
                    summary["total_umis_from_matrix"],
                    summary["total_genes_detected_from_matrix"],
                )
            except Exception as exc:
                manifest["status"] = "failed"
                manifest["error_message"] = repr(exc)
                logging.exception("Failed sample %s", sample)

            manifest_rows.append(manifest)
    finally:
        per_bin_writer.close()

    write_tables(
        out_dir=args.out_dir,
        sample_summaries=sample_summaries,
        metrics_tables=metrics_tables,
        manifest_rows=manifest_rows,
        overwrite=args.overwrite,
    )

    successes = sum(row["status"] == "success" for row in manifest_rows)
    failures = sum(row["status"] == "failed" for row in manifest_rows)
    logging.info("Done. successful_samples=%d failed_samples=%d", successes, failures)


if __name__ == "__main__":
    main()
