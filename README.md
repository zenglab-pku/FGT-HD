# FGT-HD: manuscript analysis code

Code supporting *Integrative multi-omics and high-resolution spatial transcriptomics reveal multicellular architectures of immune suppression in female genital tumors*.

This release follows the manuscript and its figure legends. It integrates retained first-version analyses with revised spatial-compartment, metaprogram, tumor-zone, HPV, multi-omics and benchmark workflows. Figure numbering follows the manuscript.

## Repository layout

```text
scripts/
  gsva_helpers.R       Shared GSVA helper sourced by the R scoring notebooks
  00_preprocessing/    Visium HD conversion and QC
  01_annotation/       Marker annotation, Spotiphy and subtype integration
  02_compartments/     Neighborhoods, ten compartments, composition and enrichment
  03_metaprograms/     NMF + Leiden, consensus programs, GSVA and spatial scores
  04_multiomics/       Bulk RNA, methylation and miRNA analyses
  05_tumor_zones/      Signed distances, spatial zones, CAF and HPV analyses
  06_cnv/              Spatial CNV and matched WES analyses
  07_hgsoc/            HGSOC CellCharter niches, DEG, GSEA and TAM annotation
  08_power/            UNI + POWER inference
  benchmarks/          Segmentation, annotation and neighborhood comparisons
plot/figure_01..05/    Figure-specific plotting notebooks and scripts
model/                 Supplied POWER MLP checkpoint; UNI weights are external
```

## Scope of this release

This is reference code for review, not an executed end-to-end pipeline. Input data, environment lockfiles, upstream sequencing processing (WES copy-number calling, alignment and quantification) and POWER model training, data splitting and evaluation are not included, so the repository is not expected to run as shipped.

Every file declares the manuscript panels it produces in a `Figures:` header.

Use `scripts/08_power/predict_pcd_from_histology.py --help` for pathology inference options.

The original MIT license is retained in [LICENSE](LICENSE). Third-party software, reference datasets and UNI weights retain their own terms. The MLP checkpoint is not the UNI foundation-model checkpoint.
