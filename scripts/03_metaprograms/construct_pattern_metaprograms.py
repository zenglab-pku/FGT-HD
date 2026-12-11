# Figures: Extended Data Fig. 3a
# Build NMF and Leiden consensus MPs within each spatial pattern.

from __future__ import annotations

# %% 1. Imports

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


# %% 2. User configuration


PROJECT_ROOT = Path(".")

CLINICAL_INFO_CSV = PROJECT_ROOT / "data/100samples_clinical_info_wt_cluster.csv"
SOURCE_OUT_DIR = PROJECT_ROOT / "data/metaprograms"


OUT_ROOT = SOURCE_OUT_DIR / "by_HD_cluster_15-6_with_leiden"


HD_CLUSTER_COLUMN = "HD_cluster"


HD_CLUSTERS_TO_RUN = None


EXPECTED_SAMPLES = 100


OVERWRITE_EXISTING = False


TOP_GENES = 50
NMF_INTRA_MIN = 35
NMF_INTRA_MAX = 10
NMF_INTER_MIN = 10
MIN_INTERSECT = 15
MIN_GROUP_SIZE = 6


INCLUDE_LEIDEN = True


# %% 3. Basic validation and HD_cluster sample mapping
if not CLINICAL_INFO_CSV.is_file():
    raise FileNotFoundError(f"Clinical information file not found: {CLINICAL_INFO_CSV}")
if not SOURCE_OUT_DIR.is_dir():
    raise FileNotFoundError(f"NMF program output directory not found: {SOURCE_OUT_DIR}")

for name, value in {
    "TOP_GENES": TOP_GENES,
    "NMF_INTRA_MIN": NMF_INTRA_MIN,
    "NMF_INTRA_MAX": NMF_INTRA_MAX,
    "NMF_INTER_MIN": NMF_INTER_MIN,
    "MIN_INTERSECT": MIN_INTERSECT,
    "MIN_GROUP_SIZE": MIN_GROUP_SIZE,
}.items():
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
if NMF_INTRA_MIN > TOP_GENES or MIN_INTERSECT > TOP_GENES:
    raise ValueError("Overlap thresholds cannot exceed TOP_GENES.")

clinical = pd.read_csv(CLINICAL_INFO_CSV, index_col=0, low_memory=False)
clinical.index = clinical.index.astype(str).str.strip()
clinical.index.name = "sample"

if not clinical.index.is_unique:
    duplicated = clinical.index[clinical.index.duplicated()].unique()[:10].tolist()
    raise ValueError(f"Clinical CSV has duplicated sample IDs. Examples: {duplicated}")
if HD_CLUSTER_COLUMN not in clinical.columns:
    raise KeyError(
        f"Clinical CSV lacks {HD_CLUSTER_COLUMN!r}. Available columns: "
        f"{clinical.columns.tolist()}"
    )

clinical[HD_CLUSTER_COLUMN] = clinical[HD_CLUSTER_COLUMN].astype("string").str.strip()
missing_cluster = clinical[HD_CLUSTER_COLUMN].isna() | clinical[HD_CLUSTER_COLUMN].eq("")
if missing_cluster.any():
    missing_samples = clinical.index[missing_cluster].tolist()
    raise ValueError(
        f"{len(missing_samples)} samples have no {HD_CLUSTER_COLUMN} assignment. "
        f"Examples: {missing_samples[:10]}"
    )

if EXPECTED_SAMPLES is not None and len(clinical) != EXPECTED_SAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_SAMPLES} samples in the clinical CSV, found {len(clinical)}. "
        "Set EXPECTED_SAMPLES = None only for an intentional subset."
    )

all_hd_clusters = sorted(clinical[HD_CLUSTER_COLUMN].unique().tolist())
if HD_CLUSTERS_TO_RUN is None:
    hd_clusters_to_run = all_hd_clusters
else:
    requested = list(HD_CLUSTERS_TO_RUN)
    unavailable = sorted(set(requested).difference(all_hd_clusters))
    if unavailable:
        raise ValueError(
            f"Requested HD_cluster values are absent from the clinical CSV: {unavailable}\n"
            f"Available: {all_hd_clusters}"
        )
    hd_clusters_to_run = requested

cluster_sample_table = clinical.loc[
    clinical[HD_CLUSTER_COLUMN].isin(hd_clusters_to_run),
    [HD_CLUSTER_COLUMN],
].copy()
cluster_sample_table.insert(0, "sample", cluster_sample_table.index)

print(
    f"Loaded {len(clinical)} samples in {len(all_hd_clusters)} HD_cluster groups. "
    f"Running: {hd_clusters_to_run}"
)
print(cluster_sample_table[HD_CLUSTER_COLUMN].value_counts().sort_index().to_string())


# %% 4. Load only the reusable program-level helpers from the main pipeline
pipeline_path = Path(__file__).with_name("identify_spatial_metaprograms.py")
spec = importlib.util.spec_from_file_location("visium_hd_16um_mp", pipeline_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not import MP pipeline from: {pipeline_path}")

pipeline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pipeline
spec.loader.exec_module(pipeline)


pipeline.np = np
pipeline.pd = pd


# %% 5. Small helper functions
def safe_folder_name(value: str) -> str:
    'Create a filesystem-safe, readable output directory name.'
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    name = name.strip("._")
    if not name:
        raise ValueError(f"Cannot create an output folder name from HD_cluster={value!r}")
    return name


def load_group_programs(sample_ids: list[str]) -> tuple[list, list]:
    'Read NMF and, optionally, Leiden programs from existing programs.csv files.'
    program_paths = [SOURCE_OUT_DIR / "per_sample" / sample / "programs.csv" for sample in sample_ids]
    missing_paths = [str(path) for path in program_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing per-sample programs.csv files:\n" + "\n".join(missing_paths)
        )

    frame = pd.concat([pd.read_csv(path) for path in program_paths], ignore_index=True)
    required_columns = {"program_id", "source", "sample", "gene", "gene_rank", "weight"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Program CSVs lack required columns: {sorted(missing_columns)}")

    frame["source"] = frame["source"].astype(str).str.strip().str.lower()
    nmf_frame = frame.loc[frame["source"].eq("nmf")].copy()
    if nmf_frame.empty:
        raise RuntimeError("No NMF programs were found after filtering source == 'nmf'.")

    leiden_frame = frame.loc[frame["source"].eq("leiden")].copy()
    if INCLUDE_LEIDEN and leiden_frame.empty:
        raise RuntimeError(
            "INCLUDE_LEIDEN=True, but no Leiden programs were found in the selected "
            "per-sample programs.csv files. Confirm that these files were created by "
            "the pipeline with Leiden enabled."
        )
    return (
        pipeline.programs_from_frame(nmf_frame),
        pipeline.programs_from_frame(leiden_frame) if INCLUDE_LEIDEN else [],
    )


def write_group_metadata(
    consensus_dir: Path,
    hd_cluster: str,
    folder_name: str,
    sample_ids: list[str],
    n_input_programs: int,
    n_robust_programs: int,
    n_input_leiden_programs: int,
    n_combined_programs: int,
    n_consensus_mps: int,
    status: str,
) -> None:
    'Add HD_cluster-specific provenance to the standard consensus metadata.'
    metadata_path = consensus_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    metadata.update({
        "analysis": (
            "HD_cluster-specific NMF + Leiden consensus MP clustering from existing "
            "per-sample program CSVs. NMF programs receive robust cross-rank/cross-sample "
            "filtering; Leiden programs enter consensus directly."
            if INCLUDE_LEIDEN else
            "HD_cluster-specific NMF-only consensus MP clustering from existing per-sample program CSVs."
        ),
        "hd_cluster_column": HD_CLUSTER_COLUMN,
        "hd_cluster": hd_cluster,
        "output_folder": folder_name,
        "sample_ids": sample_ids,
        "n_group_samples": len(sample_ids),
        "n_input_nmf_programs": n_input_programs,
        "n_robust_nmf_programs": n_robust_programs,
        "n_input_leiden_programs": n_input_leiden_programs,
        "n_combined_programs": n_combined_programs,
        "n_consensus_mps": n_consensus_mps,
        "status": status,
        "program_sources": ["nmf", "leiden"] if INCLUDE_LEIDEN else ["nmf"],
        "clustering_parameters": {
            "top_genes": TOP_GENES,
            "nmf_intra_min": NMF_INTRA_MIN,
            "nmf_intra_max": NMF_INTRA_MAX,
            "nmf_inter_min": NMF_INTER_MIN,
            "min_intersect": MIN_INTERSECT,
            "min_group_size": MIN_GROUP_SIZE,
            "founder_min_neighbours": MIN_GROUP_SIZE + 1,
            "include_leiden": INCLUDE_LEIDEN,
        },
    })
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


# %% 6. Re-run robust selection and consensus MP construction within each HD_cluster
OUT_ROOT.mkdir(parents=True, exist_ok=True)
folder_names = {cluster: safe_folder_name(cluster) for cluster in hd_clusters_to_run}
if len(set(folder_names.values())) != len(folder_names):
    raise ValueError(f"HD_cluster labels map to non-unique output folders: {folder_names}")

run_summary = []

for hd_cluster in hd_clusters_to_run:
    sample_ids = cluster_sample_table.loc[
        cluster_sample_table[HD_CLUSTER_COLUMN].eq(hd_cluster),
        "sample",
    ].tolist()
    folder_name = folder_names[hd_cluster]
    out_dir = OUT_ROOT / folder_name
    consensus_dir = out_dir / "consensus"

    if consensus_dir.exists() and any(consensus_dir.iterdir()) and not OVERWRITE_EXISTING:
        raise FileExistsError(
            f"Output already exists for HD_cluster={hd_cluster!r}: {consensus_dir}. "
            "Set OVERWRITE_EXISTING = True only if replacement is intended."
        )
    consensus_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{hd_cluster}] loading {len(sample_ids)} samples")
    nmf_programs, leiden_programs = load_group_programs(sample_ids)


    robust_nmf = pipeline.select_robust_nmf_programs(
        nmf_programs,
        intra_min=NMF_INTRA_MIN,
        intra_max=NMF_INTRA_MAX,
        inter_min=NMF_INTER_MIN,
    )

    pd.DataFrame({"sample": sample_ids, HD_CLUSTER_COLUMN: hd_cluster}).to_csv(
        out_dir / "manifest.csv", index=False
    )

    combined_programs = robust_nmf + leiden_programs

    if not combined_programs:
        write_group_metadata(
            consensus_dir, hd_cluster, folder_name, sample_ids,
            n_input_programs=len(nmf_programs), n_robust_programs=0,
            n_input_leiden_programs=len(leiden_programs), n_combined_programs=0,
            n_consensus_mps=0, status="no_robust_nmf_programs",
        )
        print(f"[{hd_cluster}] no robust NMF or Leiden programs are available; no consensus MPs written.")
        run_summary.append({
            "HD_cluster": hd_cluster, "output_folder": folder_name,
            "n_samples": len(sample_ids), "n_input_nmf_programs": len(nmf_programs),
            "n_robust_nmf_programs": 0, "n_input_leiden_programs": len(leiden_programs),
            "n_combined_programs": 0, "n_consensus_mps": 0,
            "status": "no_robust_nmf_programs",
        })
        continue

    pipeline.write_csv(
        pipeline.programs_to_frame(robust_nmf),
        consensus_dir / "robust_nmf_programs.csv",
    )
    pipeline.write_csv(
        pipeline.programs_to_frame(leiden_programs),
        consensus_dir / "leiden_programs.csv",
    )

    consensus_mps, membership = pipeline.build_consensus_mps(
        combined_programs,
        TOP_GENES,
        min_intersect=MIN_INTERSECT,
        min_group_size=MIN_GROUP_SIZE,
    )

    if not consensus_mps:
        write_group_metadata(
            consensus_dir, hd_cluster, folder_name, sample_ids,
            n_input_programs=len(nmf_programs), n_robust_programs=len(robust_nmf),
            n_input_leiden_programs=len(leiden_programs), n_combined_programs=len(combined_programs),
            n_consensus_mps=0, status="no_consensus_mps",
        )
        print(
            f"[{hd_cluster}] {len(robust_nmf)} robust programs, but none met the "
            "founder/extension criteria; consider relaxing MIN_INTERSECT or MIN_GROUP_SIZE."
        )
        run_summary.append({
            "HD_cluster": hd_cluster, "output_folder": folder_name,
            "n_samples": len(sample_ids), "n_input_nmf_programs": len(nmf_programs),
            "n_robust_nmf_programs": len(robust_nmf),
            "n_input_leiden_programs": len(leiden_programs),
            "n_combined_programs": len(combined_programs), "n_consensus_mps": 0,
            "status": "no_consensus_mps",
        })
        continue

    save_args = SimpleNamespace(
        out_dir=out_dir,
        top_genes=TOP_GENES,
        hd_cluster=hd_cluster,
        hd_cluster_column=HD_CLUSTER_COLUMN,
        source_out_dir=SOURCE_OUT_DIR,
        n_group_samples=len(sample_ids),
        nmf_intra_min=NMF_INTRA_MIN,
        nmf_intra_max=NMF_INTRA_MAX,
        nmf_inter_min=NMF_INTER_MIN,
        min_intersect=MIN_INTERSECT,
        min_group_size=MIN_GROUP_SIZE,
        founder_min_neighbours=MIN_GROUP_SIZE + 1,
    )
    pipeline.save_consensus(consensus_mps, membership, combined_programs, save_args)
    write_group_metadata(
        consensus_dir, hd_cluster, folder_name, sample_ids,
        n_input_programs=len(nmf_programs), n_robust_programs=len(robust_nmf),
        n_input_leiden_programs=len(leiden_programs), n_combined_programs=len(combined_programs),
        n_consensus_mps=len(consensus_mps), status="complete",
    )

    print(
        f"[{hd_cluster}] {len(sample_ids)} samples; {len(nmf_programs)} raw NMF -> "
        f"{len(robust_nmf)} robust NMF + {len(leiden_programs)} Leiden -> "
        f"{len(combined_programs)} input programs -> {len(consensus_mps)} consensus MPs\n"
        f"  saved: {consensus_dir}"
    )
    run_summary.append({
        "HD_cluster": hd_cluster, "output_folder": folder_name,
        "n_samples": len(sample_ids), "n_input_nmf_programs": len(nmf_programs),
        "n_robust_nmf_programs": len(robust_nmf),
        "n_input_leiden_programs": len(leiden_programs),
        "n_combined_programs": len(combined_programs),
        "n_consensus_mps": len(consensus_mps),
        "status": "complete",
    })


# %% 7. Save cross-group manifests and a concise run summary
cluster_sample_table.to_csv(OUT_ROOT / "hd_cluster_sample_manifest.csv", index=False)
pd.DataFrame(run_summary).to_csv(OUT_ROOT / "run_summary.csv", index=False)

print("\nFinished HD_cluster-specific MP construction.")
print(f"Sample-to-cluster manifest: {OUT_ROOT / 'hd_cluster_sample_manifest.csv'}")
print(f"Run summary: {OUT_ROOT / 'run_summary.csv'}")
