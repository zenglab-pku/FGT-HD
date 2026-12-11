# Figures: Fig. 1; Extended Data Fig. 1
# Annotate 2-um spots and transfer labels with count reconstruction to 8-um bins.

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path


def marker_scores(expression, gene_names, markers):
    """Score 2-um spots using detected marker counts and inverse log abundance."""
    from scipy import sparse
    x = sparse.csc_matrix(expression)
    names = pd.Index(gene_names)
    scores = np.zeros((x.shape[0], len(markers)), dtype=np.float32)
    for column, (label, genes) in enumerate(markers.items()):
        indices = names.get_indexer([g for g in dict.fromkeys(genes) if g in names])
        if not len(indices):
            continue
        selected = x[:, indices]
        sums = np.asarray(selected.sum(axis=0)).ravel()
        detected = np.diff(selected.indptr)
        mean_positive = np.divide(sums, detected, out=np.zeros(len(indices)), where=detected > 0)
        relative = np.log10(mean_positive.sum() + 1e-10)
        if np.isclose(relative, 0):
            raise ValueError(f"Undefined inverse-log abundance for lineage {label}.")
        scores[:, column] = np.asarray((selected > 0).sum(axis=1)).ravel() / relative
    max_scores = scores.max(axis=1)
    labels = np.asarray(list(markers), dtype=object)[scores.argmax(axis=1)]
    labels[max_scores <= 0] = "Others"
    return labels


def transfer_labels_and_counts(raw_2um, annotated_2um, target_8um, weight_baseline=None):
    """Transfer weighted labels and reconstruct selected 2-um counts sparsely."""
    from scipy import sparse
    counts = annotated_2um.obs["annotations"].value_counts()
    counts = counts[counts > 0]
    baseline = counts.max() if weight_baseline is None else weight_baseline
    if baseline < counts.max():
        raise ValueError("The weight baseline must be at least the largest lineage count.")
    weights = np.log(float(baseline)) - np.log(counts.astype(float))
    coordinates = annotated_2um.obs[["array_row", "array_col"]].to_numpy(dtype=int) // 4
    target_coords = target_8um.obs[["array_row", "array_col"]].to_numpy(dtype=int)
    key_to_target = {tuple(c): i for i, c in enumerate(target_coords)}
    if len(key_to_target) != len(target_coords):
        raise ValueError("8-um grid coordinates must be unique.")
    grouping = {}
    labels_2um = annotated_2um.obs["annotations"].astype(str).to_numpy()
    for i, coord in enumerate(coordinates):
        if tuple(coord) in key_to_target:
            grouping.setdefault(key_to_target[tuple(coord)], []).append(i)
    labels_8um = np.full(target_8um.n_obs, "Others", dtype=object)
    rows, cols = [], []
    raw_positions = raw_2um.obs_names.get_indexer(annotated_2um.obs_names)
    if (raw_positions < 0).any():
        raise ValueError("Annotated 2-um IDs are absent from the raw count matrix.")
    # Weight non-unassigned labels, then retain matching or unassigned sub-bins.
    for target, indices in grouping.items():
        local = pd.Series(labels_2um[indices]).value_counts()
        local = local.drop("Others", errors="ignore")
        if not local.empty:
            labels_8um[target] = (local * weights.reindex(local.index)).idxmax()
        selected = [i for i in indices if labels_2um[i] in (labels_8um[target], "Others")]
        rows.extend([target] * len(selected))
        cols.extend(raw_positions[selected])
    selection = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(target_8um.n_obs, raw_2um.n_obs))
    reconstructed = selection @ sparse.csr_matrix(raw_2um.X)
    return labels_8um, reconstructed


def annotate_sample(sample_dir, marker_path, weight_baseline=None):
    import scanpy as sc
    import anndata as ad
    import squidpy as sq
    sample_dir = Path(sample_dir)
    with open(marker_path) as handle:
        markers = json.load(handle)
    # Apply the resolution-specific QC and normalize the marker-scoring matrix.
    raw_2um = sq.read.visium(sample_dir / "outs/binned_outputs/square_002um")
    target = sq.read.visium(sample_dir / "outs/binned_outputs/square_008um")
    raw_2um = raw_2um[:, ~raw_2um.var_names.duplicated()].copy()
    target = target[:, ~target.var_names.duplicated()].copy()
    raw_2um = raw_2um[:, ~raw_2um.var_names.isin(["IGKC", "IGHG1"])].copy()
    target = target[:, ~target.var_names.isin(["IGKC", "IGHG1"])].copy()
    sc.pp.filter_cells(raw_2um, min_genes=1)
    sc.pp.filter_cells(raw_2um, min_counts=5)
    sc.pp.filter_genes(raw_2um, min_cells=5)
    sc.pp.filter_cells(target, min_genes=3)
    sc.pp.filter_cells(target, min_counts=20)
    scored = raw_2um.copy()
    sc.pp.normalize_total(scored, target_sum=1e4)
    sc.pp.log1p(scored)
    scored.obs["annotations"] = marker_scores(scored.X, scored.var_names, markers)
    labels, reconstructed = transfer_labels_and_counts(raw_2um, scored, target, weight_baseline)
    output = ad.AnnData(X=reconstructed, obs=target.obs.copy(), var=raw_2um.var.copy(), obsm=dict(target.obsm), uns=dict(target.uns))
    output.obs["annotations"] = pd.Categorical(labels)
    output.obs["sample"] = sample_dir.name
    output.obs_names = output.obs_names.astype(str) + "_" + sample_dir.name
    output.layers["counts"] = output.X.copy()
    output.var["mt"] = output.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(output, qc_vars=["mt"], percent_top=None, inplace=True)
    output.obs["nUMI"] = output.obs["total_counts"]
    sc.pp.normalize_total(output, target_sum=1e4)
    sc.pp.log1p(output)
    output.write_h5ad(sample_dir / "outs/adata_anno.h5ad")
    return output


def main():
    parser = argparse.ArgumentParser(description="Annotate 2-um spots and reconstruct 8-um expression.")
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--markers", type=Path, default=Path("data/geneset/cell_markers.json"))
    parser.add_argument("--weight-baseline", type=float, default=None,
                        help="Author-specified maximum count baseline for an exceptional sample such as S92.")
    args = parser.parse_args()
    annotate_sample(args.sample_dir, args.markers, args.weight_baseline)


if __name__ == "__main__":
    main()
