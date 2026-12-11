# Figures: Extended Data Fig. 3
# Score pattern-specific MPs in 8-um bins.

from __future__ import annotations

# %% 1. Imports and user configuration

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(
    "."
).resolve()

H5AD_PATH = PROJECT_ROOT / "data/h5ad/100samples_before_clustering.h5ad"
CLINICAL_INFO_CSV = PROJECT_ROOT / "data/100samples_clinical_info_wt_cluster.csv"
MP_ROOT = (
    PROJECT_ROOT
    / "data/metaprograms/by_HD_cluster_15-6_with_leiden"
)
OUT_DIR = (
    PROJECT_ROOT
    / "data/metaprograms/HD_cluster_specific_mp_scores_h5ad"
)

SAMPLE_COLUMN = "sample"
HD_CLUSTER_COLUMN = "HD_cluster"
COUNTS_LAYER = None
SPATIAL_KEY = "spatial"
EXPECTED_SAMPLES = 100


SAMPLES_TO_SCORE: list[str] | None = None


APPLY_SPOT_QC = False
APPLY_GENE_EXPRESSION_FILTER = False
MIN_UMIS = 1
MIN_GENES = 1
MAX_MITO_PCT = 100

THREADS = 8
RESUME = True

for input_path in (H5AD_PATH, CLINICAL_INFO_CSV):
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
if not MP_ROOT.is_dir():
    raise FileNotFoundError(f"HD-cluster MP directory not found: {MP_ROOT}")
if THREADS < 1:
    raise ValueError("THREADS must be >= 1.")

SCORES_DIR = OUT_DIR / "scores"
SCORES_DIR.mkdir(parents=True, exist_ok=True)


# %% 2. Load shared preprocessing and scoring functions
NMF_MP_DIR = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pipeline = load_module("visium_hd_16um_mp", NMF_MP_DIR / "identify_spatial_metaprograms.py")
pipeline.configure_thread_environment(
    SimpleNamespace(threads=THREADS, nmf_parallel_runs=1)
)
pipeline.load_dependencies()

reference_scorer = load_module(
    "score_predefined_mps_helpers",
    NMF_MP_DIR / "100samples/score_metaprogram_signatures.py",
)


# %% 3. Read the sample-to-HD_cluster mapping
clinical = pipeline.pd.read_csv(
    CLINICAL_INFO_CSV,
    index_col=0,
    low_memory=False,
)
clinical.index = clinical.index.astype(str).str.strip()
clinical.index.name = "sample"

if not clinical.index.is_unique:
    duplicated = clinical.index[clinical.index.duplicated()].unique().tolist()
    raise ValueError(f"Clinical table contains duplicated samples: {duplicated[:10]}")
if HD_CLUSTER_COLUMN not in clinical.columns:
    raise KeyError(
        f"Clinical table lacks {HD_CLUSTER_COLUMN!r}. Available columns: "
        f"{clinical.columns.tolist()}"
    )

clinical[HD_CLUSTER_COLUMN] = (
    clinical[HD_CLUSTER_COLUMN].astype("string").str.strip()
)
missing_subtype = (
    clinical[HD_CLUSTER_COLUMN].isna()
    | clinical[HD_CLUSTER_COLUMN].eq("")
)
if missing_subtype.any():
    raise ValueError(
        "Samples without an HD_cluster assignment: "
        + ", ".join(clinical.index[missing_subtype].tolist()[:10])
    )

sample_to_subtype = clinical[HD_CLUSTER_COLUMN].to_dict()
print(
    clinical[HD_CLUSTER_COLUMN]
    .value_counts()
    .sort_index()
    .rename("n_samples")
    .to_string()
)


# %% 4. Load the MP signatures for every spatial subtype once
subtype_signatures = {}
signature_manifest = []

for hd_cluster in sorted(clinical[HD_CLUSTER_COLUMN].unique()):
    mp_genes_path = MP_ROOT / str(hd_cluster) / "consensus" / "mp_genes.csv"
    if not mp_genes_path.is_file():
        raise FileNotFoundError(
            f"No mp_genes.csv for HD_cluster={hd_cluster!r}: {mp_genes_path}"
        )

    mp_genes = pipeline.pd.read_csv(mp_genes_path, low_memory=False)
    required_columns = {"mp_id", "gene", "gene_rank"}
    missing_columns = required_columns.difference(mp_genes.columns)
    if missing_columns:
        raise ValueError(
            f"{mp_genes_path} lacks columns: {sorted(missing_columns)}"
        )

    mp_genes["gene"] = mp_genes["gene"].astype(str).str.strip().str.upper()
    mp_genes["gene_rank"] = pipeline.pd.to_numeric(
        mp_genes["gene_rank"], errors="raise"
    )
    mp_genes = mp_genes.loc[mp_genes["gene_rank"].between(1, 50)].copy()

    signatures = []
    for mp_id, group in mp_genes.groupby("mp_id", sort=False, observed=True):
        genes = tuple(group.sort_values("gene_rank")["gene"])
        if len(genes) != 50 or len(set(genes)) != 50:
            raise ValueError(
                f"{hd_cluster}|{mp_id}: expected 50 unique signature genes."
            )

        score_name = f"{hd_cluster}|{mp_id}"
        signatures.append({"mp_id": score_name, "genes": genes})
        signature_manifest.append(
            {
                "HD_cluster": hd_cluster,
                "mp_id": mp_id,
                "score_column": score_name,
                "n_genes": len(genes),
                "mp_genes_path": str(mp_genes_path),
            }
        )

    if not signatures:
        raise ValueError(f"No MP signatures loaded for {hd_cluster}.")
    subtype_signatures[str(hd_cluster)] = signatures

pipeline.pd.DataFrame(signature_manifest).to_csv(
    OUT_DIR / "subtype_mp_signature_manifest.csv",
    index=False,
)
print("\nMP signatures loaded by HD_cluster:")
for hd_cluster, signatures in subtype_signatures.items():
    print(f"  {hd_cluster}: {len(signatures)} MPs")


# %% 5. Parameters for the shared h5ad preprocessing function
score_args = SimpleNamespace(
    counts_layer=COUNTS_LAYER,
    spatial_key=SPATIAL_KEY,
    no_spot_qc=not APPLY_SPOT_QC,
    no_gene_expression_filter=not APPLY_GENE_EXPRESSION_FILTER,
    min_umis=MIN_UMIS,
    min_genes=MIN_GENES,
    max_mito_pct=MAX_MITO_PCT,
    ranks=list(range(2, 12)),
)


# %% 6. Open the integrated h5ad in backed mode and identify samples
h5ad = pipeline.sc.read_h5ad(H5AD_PATH, backed="r")
if SAMPLE_COLUMN not in h5ad.obs.columns:
    h5ad.file.close()
    raise KeyError(f"h5ad obs does not contain {SAMPLE_COLUMN!r}.")

if h5ad.obs[SAMPLE_COLUMN].isna().any():
    h5ad.file.close()
    raise ValueError(f"h5ad obs[{SAMPLE_COLUMN!r}] contains missing values.")

sample_values = h5ad.obs[SAMPLE_COLUMN].astype(str).to_numpy()
all_h5ad_samples = list(pipeline.pd.Index(sample_values).drop_duplicates())

if SAMPLES_TO_SCORE is None:
    samples = all_h5ad_samples
    if len(samples) != EXPECTED_SAMPLES:
        h5ad.file.close()
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} samples in h5ad, found {len(samples)}."
        )
else:
    samples = list(dict.fromkeys(map(str, SAMPLES_TO_SCORE)))
    missing_h5ad_samples = sorted(set(samples).difference(all_h5ad_samples))
    if missing_h5ad_samples:
        h5ad.file.close()
        raise KeyError(
            "Requested samples absent from h5ad: "
            + ", ".join(missing_h5ad_samples)
        )

missing_clinical_samples = sorted(set(samples).difference(sample_to_subtype))
if missing_clinical_samples:
    h5ad.file.close()
    raise KeyError(
        "h5ad samples absent from the clinical table: "
        + ", ".join(missing_clinical_samples)
    )

sample_mapping = pipeline.pd.DataFrame(
    {
        "sample": samples,
        "HD_cluster": [sample_to_subtype[sample] for sample in samples],
    }
)
sample_mapping.to_csv(OUT_DIR / "sample_hd_cluster_mapping.csv", index=False)
print(f"\nScoring {len(samples)} samples.")


# %% 7. Score each sample with only its own subtype's MPs
manifest = []
failures = []

try:
    for sample_number, sample in enumerate(samples, start=1):
        hd_cluster = str(sample_to_subtype[sample])
        signatures = subtype_signatures[hd_cluster]
        score_stem = SCORES_DIR / sample
        existing_score = next(
            (
                path
                for path in (
                    score_stem.with_suffix(".parquet"),
                    score_stem.with_suffix(".csv.gz"),
                )
                if path.is_file() and path.stat().st_size > 0
            ),
            None,
        )

        if RESUME and existing_score is not None:
            print(
                f"[{sample_number}/{len(samples)}] skip: {sample} "
                f"({hd_cluster})"
            )
            manifest.append(
                {
                    "sample": sample,
                    "HD_cluster": hd_cluster,
                    "n_mps": len(signatures),
                    "status": "skipped",
                    "score_path": str(existing_score),
                }
            )
            continue

        print(
            f"[{sample_number}/{len(samples)}] score: {sample} "
            f"({hd_cluster}, {len(signatures)} MPs)"
        )
        try:
            sample_mask = pipeline.np.asarray(sample_values == sample)
            sample_adata = h5ad[sample_mask].to_memory()
            data = reference_scorer.preprocess_h5ad_sample(
                sample_adata,
                sample,
                score_args,
                pipeline,
            )
            del sample_adata


            score_table = pipeline.score_mps(data, signatures)
            score_table.insert(1, "HD_cluster", hd_cluster)
            score_path = pipeline.write_score_table(score_table, score_stem)

            manifest.append(
                {
                    "sample": sample,
                    "HD_cluster": hd_cluster,
                    "n_mps": len(signatures),
                    "n_bins": score_table.shape[0],
                    "status": "complete",
                    "score_path": str(score_path),
                }
            )
            del data, score_table
        except Exception as error:
            failures.append(f"{sample} ({hd_cluster}): {error}")
            manifest.append(
                {
                    "sample": sample,
                    "HD_cluster": hd_cluster,
                    "n_mps": len(signatures),
                    "status": "failed",
                    "error": repr(error),
                }
            )
            print(f"  failed: {error}")
finally:
    h5ad.file.close()


# %% 8. Save the run manifest
pipeline.pd.DataFrame(manifest).to_csv(OUT_DIR / "manifest.csv", index=False)

if failures:
    raise RuntimeError(
        "Some samples failed. Fix the errors and rerun with RESUME=True:\n"
        + "\n".join(failures)
    )

print(f"Finished. Per-sample score tables are in: {SCORES_DIR}")
