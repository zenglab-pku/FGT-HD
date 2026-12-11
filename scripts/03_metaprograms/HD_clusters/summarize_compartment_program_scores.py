# Figures: Fig. 2f
# Summarize consensus program scores by cellular compartment.

from __future__ import annotations

# %% 1. Imports and paths

import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(
    "."
).resolve()

CLINICAL_CSV = PROJECT_ROOT / "data/100samples_clinical_info_wt_cluster.csv"
INTEGRATED_OBS_CSV = (
    PROJECT_ROOT / "data/h5ad/100samples_integrated_obs.csv"
)
PROGRAM_GENES_CSV = (
    PROJECT_ROOT
    / "data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/"
    "cross_cluster_program_top50_genes_long.csv"
)
SCORE_ROOT = (
    PROJECT_ROOT
    / "data/metaprograms/GSVA_HD_vs_RNA/MP_cluster/"
    "cross_cluster_program_scores_h5ad"
)
SCORE_DIR = SCORE_ROOT / "scores"
OUT_DIR = SCORE_ROOT / "CN10_summary"


# %% 2. Parameters to edit


MIN_NUMI = 20


REQUIRE_ALL_SCORE_FILES = True


EXPECTED_PROGRAMS = 7
EXPECTED_SAMPLES = 100


MISSING_CN_LABEL = "None"


CN_ANNOTATIONS = [
    "Mixed",
    "SMC enriched",
    "Stromal enriched",
    "Myeloid enriched",
    "Endothelium enriched",
    "Tumor core",
    "Necrosis",
    "B/plasma-enriched",
    "Immune infiltrated",
    "Immune aggregates",
]
CN_REPLACE_MAP = {
    f"CN{number}": annotation
    for number, annotation in enumerate(CN_ANNOTATIONS, start=1)
}


# %% 3. Small helper functions
def normalise_text(values):
    "Strip whitespace while retaining pandas' nullable string dtype."
    return values.astype("string").str.strip()


def locate_score_file(sample):
    'Prefer the requested Parquet input; accept scoring-script fallbacks.'
    candidates = [
        SCORE_DIR / f"{sample}.parquet",
        SCORE_DIR / f"{sample}.csv.gz",
        SCORE_DIR / f"{sample}.csv",
    ]
    return next((path for path in candidates if path.is_file()), None)


def get_columns(path):
    if path.name.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq

            return pq.ParquetFile(path).schema.names
        except ImportError:
            return list(pd.read_parquet(path).columns)
    return list(pd.read_csv(path, nrows=0).columns)


def read_columns(path, columns):
    if path.name.endswith(".parquet"):
        return pd.read_parquet(path, columns=columns)
    return pd.read_csv(path, usecols=columns, low_memory=False)


def ordered_cn_values(values):
    'Return observed compartments in biological order, then unknown labels.'
    observed = list(pd.Index(values).dropna().unique())
    order = [name for name in CN_ANNOTATIONS if name in observed]
    order += [name for name in observed if name not in order]
    return order


# %% 4. Read the seven consensus-program names in their established order
program_table = pd.read_csv(PROGRAM_GENES_CSV, low_memory=False)
if "program_class" not in program_table.columns:
    raise KeyError(f"program_class is absent from {PROGRAM_GENES_CSV}")

program_names = list(
    dict.fromkeys(normalise_text(program_table["program_class"]).dropna().tolist())
)
if len(program_names) != EXPECTED_PROGRAMS:
    raise ValueError(
        f"Expected {EXPECTED_PROGRAMS} consensus programs, found "
        f"{len(program_names)} in {PROGRAM_GENES_CSV}: {program_names}"
    )

print(f"Consensus programs ({len(program_names)}):")
print("\n".join(f"  - {name}" for name in program_names))


# %% 5. Read sample-to-spatial-pattern annotations
clinical = pd.read_csv(CLINICAL_CSV, index_col=0, low_memory=False)
if "HD_cluster" not in clinical.columns:
    raise KeyError(f"HD_cluster is absent from {CLINICAL_CSV}")

clinical.index = normalise_text(pd.Series(clinical.index)).to_numpy()
if not clinical.index.is_unique:
    duplicated = clinical.index[clinical.index.duplicated()].unique()[:10].tolist()
    raise ValueError(f"Clinical sample index is not unique; examples: {duplicated}")
clinical["HD_cluster"] = normalise_text(clinical["HD_cluster"])
sample_to_hd_cluster = clinical["HD_cluster"].to_dict()


# %% 6. Read and clean the bin-level CN_10 annotations
obs_all = pd.read_csv(INTEGRATED_OBS_CSV, index_col=0, low_memory=False)
if not obs_all.index.is_unique:
    duplicated = obs_all.index[obs_all.index.duplicated()].unique()[:10].tolist()
    raise ValueError(f"integrated_obs index is not unique; examples: {duplicated}")

required_obs_cols = {"sample", "CN_10"}
if MIN_NUMI is not None:
    required_obs_cols.add("nUMI")
missing_obs_cols = sorted(required_obs_cols.difference(obs_all.columns))
if missing_obs_cols:
    raise KeyError(f"Missing columns in integrated_obs: {missing_obs_cols}")

obs_all.index = normalise_text(pd.Series(obs_all.index)).to_numpy()
obs_all["sample"] = normalise_text(obs_all["sample"])


samples = list(obs_all["sample"].dropna().drop_duplicates())
if len(samples) != EXPECTED_SAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_SAMPLES} samples in integrated_obs, found "
        f"{len(samples)}"
    )

if MIN_NUMI is not None:
    obs_all["nUMI"] = pd.to_numeric(obs_all["nUMI"], errors="coerce")
    obs_all = obs_all.loc[obs_all["nUMI"].ge(MIN_NUMI)].copy()

obs_all["CN_10"] = (
    normalise_text(obs_all["CN_10"])
    .fillna(MISSING_CN_LABEL)
    .replace("", MISSING_CN_LABEL)
    .replace(CN_REPLACE_MAP)
)

print(f"Integrated obs retained: {len(obs_all):,} bins from {len(samples)} samples")


# %% 7. Align every score table and calculate sample-by-compartment means
OUT_DIR.mkdir(parents=True, exist_ok=True)

sample_long_frames = []
alignment_rows = []
missing_score_samples = []

for sample_number, sample in enumerate(samples, start=1):
    print(f"[{sample_number}/{len(samples)}] {sample}")
    score_path = locate_score_file(sample)
    if score_path is None:
        missing_score_samples.append(sample)
        continue

    available_cols = get_columns(score_path)
    required_score_cols = {"barcode", *program_names}
    missing_score_cols = sorted(required_score_cols.difference(available_cols))
    if missing_score_cols:
        raise KeyError(f"{score_path} lacks columns: {missing_score_cols}")

    read_cols = ["barcode", *program_names]
    if "sample" in available_cols:
        read_cols.append("sample")
    score = read_columns(score_path, read_cols)

    if "sample" in score.columns:
        file_samples = set(normalise_text(score["sample"]).dropna().unique())
        if file_samples and file_samples != {sample}:
            raise ValueError(
                f"Unexpected sample values in {score_path}: {sorted(file_samples)}"
            )

    score["cell_id"] = normalise_text(score["barcode"])
    score = score.set_index("cell_id")[program_names]
    if not score.index.is_unique:
        duplicated = score.index[score.index.duplicated()].unique()[:10].tolist()
        raise ValueError(f"Duplicate bin IDs in {score_path}: {duplicated}")
    score[program_names] = score[program_names].apply(pd.to_numeric, errors="coerce")

    sample_obs = obs_all.loc[
        obs_all["sample"].eq(sample), ["sample", "CN_10"]
    ].copy()
    n_matched = int(score.index.isin(sample_obs.index).sum())
    alignment_rows.append(
        {
            "sample": sample,
            "HD_cluster": sample_to_hd_cluster.get(sample, pd.NA),
            "score_file": str(score_path),
            "n_bins_in_integrated_obs": len(sample_obs),
            "n_rows_in_score_file": len(score),
            "n_score_rows_matched_to_obs": n_matched,
            "n_score_rows_not_in_obs": len(score) - n_matched,
            "fraction_obs_bins_with_any_program_score": np.nan,
        }
    )

    aligned = sample_obs.join(score, how="left")
    aligned["has_any_program_score"] = aligned[program_names].notna().any(axis=1)
    alignment_rows[-1]["fraction_obs_bins_with_any_program_score"] = float(
        aligned["has_any_program_score"].mean()
    )

    grouped = aligned.groupby("CN_10", observed=True, sort=False)
    mean_scores = grouped[program_names].mean()
    valid_counts = grouped[program_names].count()
    cn_bin_counts = grouped.size()
    cn_any_score_counts = grouped["has_any_program_score"].sum()

    sample_long = mean_scores.reset_index().melt(
        id_vars="CN_10",
        value_vars=program_names,
        var_name="program",
        value_name="mean_program_score",
    )
    count_long = valid_counts.reset_index().melt(
        id_vars="CN_10",
        value_vars=program_names,
        var_name="program",
        value_name="n_bins_with_program_score",
    )
    sample_long = sample_long.merge(
        count_long,
        on=["CN_10", "program"],
        how="left",
        validate="one_to_one",
    )
    sample_long.insert(0, "sample", sample)
    sample_long.insert(1, "HD_cluster", sample_to_hd_cluster.get(sample, pd.NA))
    sample_long["n_bins_with_any_program_score"] = sample_long["CN_10"].map(
        cn_any_score_counts
    )
    sample_long["n_bins_in_CN10"] = sample_long["CN_10"].map(cn_bin_counts)
    sample_long_frames.append(sample_long)

if missing_score_samples and REQUIRE_ALL_SCORE_FILES:
    raise FileNotFoundError(
        "Score files are missing for samples: " + ", ".join(missing_score_samples)
    )
if missing_score_samples:
    print("Warning: missing score files: " + ", ".join(missing_score_samples))
if not sample_long_frames:
    raise ValueError(f"No score tables were read from {SCORE_DIR}")

per_sample_long = pd.concat(sample_long_frames, ignore_index=True)
cn_order = ordered_cn_values(per_sample_long["CN_10"])
per_sample_long["CN_10"] = pd.Categorical(
    per_sample_long["CN_10"], categories=cn_order, ordered=True
)
per_sample_long["program"] = pd.Categorical(
    per_sample_long["program"], categories=program_names, ordered=True
)
per_sample_long = per_sample_long.sort_values(
    ["sample", "CN_10", "program"], kind="stable"
).reset_index(drop=True)


# %% 8. Build pooled-bin and sample-balanced cohort summaries


per_sample_long["program_score_sum"] = (
    per_sample_long["mean_program_score"]
    * per_sample_long["n_bins_with_program_score"]
)

summary_rows = []
for (cn_label, program), group in per_sample_long.groupby(
    ["CN_10", "program"], observed=True, sort=False
):
    sample_means = group["mean_program_score"].dropna()
    n_valid_bins = int(group["n_bins_with_program_score"].sum())
    pooled_mean = (
        group["program_score_sum"].sum(min_count=1) / n_valid_bins
        if n_valid_bins > 0
        else np.nan
    )
    sample_sd = sample_means.std(ddof=1)
    n_samples = int(sample_means.size)
    summary_rows.append(
        {
            "CN_10": cn_label,
            "program": program,
            "pooled_bin_mean_score": pooled_mean,
            "sample_balanced_mean_score": sample_means.mean(),
            "sample_median_score": sample_means.median(),
            "sample_sd": sample_sd,
            "sample_sem": sample_sd / np.sqrt(n_samples) if n_samples > 1 else np.nan,
            "n_samples_with_program_score": n_samples,
            "n_bins_with_program_score": n_valid_bins,
            "n_bins_in_CN10": int(group["n_bins_in_CN10"].sum()),
        }
    )

cohort_long = pd.DataFrame(summary_rows)
cohort_long["CN_10"] = pd.Categorical(
    cohort_long["CN_10"], categories=cn_order, ordered=True
)
cohort_long["program"] = pd.Categorical(
    cohort_long["program"], categories=program_names, ordered=True
)
cohort_long = cohort_long.sort_values(["CN_10", "program"], kind="stable")


# %% 9. Save plot-ready long and wide tables plus alignment QC
per_sample_long_path = OUT_DIR / "per_sample_mean_program_scores_by_CN10_long.csv"
per_sample_wide_path = OUT_DIR / "per_sample_mean_program_scores_by_CN10_wide.csv"
cohort_long_path = OUT_DIR / "cohort_mean_program_scores_by_CN10_long.csv"
pooled_wide_path = OUT_DIR / "cohort_pooled_bin_mean_scores_by_CN10_wide.csv"
balanced_wide_path = (
    OUT_DIR / "cohort_sample_balanced_mean_scores_by_CN10_wide.csv"
)
alignment_path = OUT_DIR / "score_alignment_by_sample.csv"

per_sample_long.drop(columns="program_score_sum").to_csv(
    per_sample_long_path, index=False
)
per_sample_wide = per_sample_long.pivot(
    index=["sample", "HD_cluster", "CN_10"],
    columns="program",
    values="mean_program_score",
).reset_index()
per_sample_wide.to_csv(per_sample_wide_path, index=False)
cohort_long.to_csv(cohort_long_path, index=False)

pooled_wide = cohort_long.pivot(
    index="CN_10", columns="program", values="pooled_bin_mean_score"
).reindex(index=cn_order, columns=program_names)
pooled_wide.to_csv(pooled_wide_path, index=True)

balanced_wide = cohort_long.pivot(
    index="CN_10", columns="program", values="sample_balanced_mean_score"
).reindex(index=cn_order, columns=program_names)
balanced_wide.to_csv(balanced_wide_path, index=True)

pd.DataFrame(alignment_rows).to_csv(alignment_path, index=False)

print("Finished. Outputs:")
for output_path in [
    per_sample_long_path,
    per_sample_wide_path,
    cohort_long_path,
    pooled_wide_path,
    balanced_wide_path,
    alignment_path,
]:
    print(f"  - {output_path}")
