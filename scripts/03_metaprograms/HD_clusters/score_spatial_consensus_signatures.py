# Figures: Fig. 2f-g; Figs. 3-4
# Score seven consensus transcriptional programs in 8-um bins.

from __future__ import annotations

# %% 1. Imports and paths

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(
    "."
).resolve()

H5AD_PATH = PROJECT_ROOT / "data/h5ad/100samples_before_clustering.h5ad"
PROGRAM_GENES_CSV = (
    PROJECT_ROOT
    / "data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/cross_cluster_program_top50_genes_long.csv"
)
OUT_DIR = (
    PROJECT_ROOT
    / "data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/cross_cluster_program_scores_h5ad"
)

SAMPLE_COLUMN = "sample"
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

if not H5AD_PATH.is_file():
    raise FileNotFoundError(f"h5ad not found: {H5AD_PATH}")
if not PROGRAM_GENES_CSV.is_file():
    raise FileNotFoundError(f"Program genes not found: {PROGRAM_GENES_CSV}")
if THREADS < 1:
    raise ValueError("THREADS must be >= 1.")

SCORES_DIR = OUT_DIR / "scores"
SCORES_DIR.mkdir(parents=True, exist_ok=True)


# %% 2. Load shared pipeline functions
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


# %% 3. Read the seven top-50 program signatures
signature_table = pipeline.pd.read_csv(PROGRAM_GENES_CSV, low_memory=False)
required_columns = {"program_class", "class_gene_rank", "gene"}
missing_columns = required_columns.difference(signature_table.columns)
if missing_columns:
    raise ValueError(f"Signature table lacks columns: {sorted(missing_columns)}")

signature_table["program_class"] = (
    signature_table["program_class"].astype(str).str.strip()
)
signature_table["gene"] = signature_table["gene"].astype(str).str.strip().str.upper()
signature_table["class_gene_rank"] = pipeline.pd.to_numeric(
    signature_table["class_gene_rank"], errors="raise"
)
signature_table = signature_table.loc[
    signature_table["class_gene_rank"].between(1, 50)
].copy()

program_signatures = []
for program_name, group in signature_table.groupby(
    "program_class", sort=False, observed=True
):
    genes = tuple(group.sort_values("class_gene_rank")["gene"])
    if len(genes) != 50 or len(set(genes)) != 50:
        raise ValueError(f"{program_name}: signature must contain 50 unique genes.")
    program_signatures.append({"mp_id": program_name, "genes": genes})

program_names = [signature["mp_id"] for signature in program_signatures]
if not program_names:
    raise ValueError("No program signatures were loaded.")

print(f"Loaded {len(program_names)} programs:")
print("\n".join(f"  - {name}" for name in program_names))


# %% 4. Parameters used by the existing h5ad preprocessing function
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


# %% 5. Open the h5ad in backed mode and identify samples
h5ad = pipeline.sc.read_h5ad(H5AD_PATH, backed="r")
if SAMPLE_COLUMN not in h5ad.obs:
    h5ad.file.close()
    raise KeyError(f"obs does not contain {SAMPLE_COLUMN!r}.")

sample_values = h5ad.obs[SAMPLE_COLUMN].astype(str).to_numpy()
all_samples = list(pipeline.pd.Index(sample_values).drop_duplicates())

if SAMPLES_TO_SCORE is None:
    samples = all_samples
    if len(samples) != EXPECTED_SAMPLES:
        h5ad.file.close()
        raise ValueError(f"Expected {EXPECTED_SAMPLES} samples, found {len(samples)}.")
else:
    samples = list(dict.fromkeys(map(str, SAMPLES_TO_SCORE)))
    missing_samples = sorted(set(samples).difference(all_samples))
    if missing_samples:
        h5ad.file.close()
        raise KeyError("Samples absent from h5ad: " + ", ".join(missing_samples))

print(f"Scoring {len(samples)} samples.")


# %% 6. Score each sample and save one table per sample
manifest = []
failures = []

try:
    for sample_number, sample in enumerate(samples, start=1):
        score_stem = SCORES_DIR / sample
        existing_paths = [
            score_stem.with_suffix(".parquet"),
            score_stem.with_suffix(".csv.gz"),
        ]
        existing_score = next(
            (path for path in existing_paths if path.is_file() and path.stat().st_size > 0),
            None,
        )

        if RESUME and existing_score is not None:
            print(f"[{sample_number}/{len(samples)}] skip: {sample}")
            manifest.append(
                {"sample": sample, "status": "skipped", "score_path": str(existing_score)}
            )
            continue

        print(f"[{sample_number}/{len(samples)}] score: {sample}")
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


            score_table = pipeline.score_mps(data, program_signatures)
            score_path = pipeline.write_score_table(score_table, score_stem)

            manifest.append(
                {
                    "sample": sample,
                    "status": "complete",
                    "n_bins": score_table.shape[0],
                    "score_path": str(score_path),
                }
            )
            del data, score_table
        except Exception as error:
            failures.append(f"{sample}: {error}")
            manifest.append(
                {"sample": sample, "status": "failed", "error": repr(error)}
            )
            print(f"  failed: {error}")
finally:
    h5ad.file.close()


# %% 7. Save a concise run manifest
pipeline.pd.DataFrame(manifest).to_csv(OUT_DIR / "manifest.csv", index=False)

if failures:
    raise RuntimeError(
        "Some samples failed. Fix the errors and rerun with RESUME=True:\n"
        + "\n".join(failures)
    )

print(f"Finished. Score tables are in: {SCORES_DIR}")
