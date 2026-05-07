# FGT-HD

## Folder Structure

This file provides an overview of the code folders.

```
FGT-HD/
├── model/               # Pre-trained UNI model file
├── plot/                # Code for plotting, organized by figure number
└── script/              # Code for bioinformatics analysis, organised in the order of the analysis workflow
```

### model/ Directory

POWER is a predictive framework based on a pathology foundation model (UNI), enabling robust stratification of prognosis and anti-angiogenic therapy response using H&E images.

### plot/ Directory

Code for reproducing all figures in the paper, organized by figure number:

- **`Fig1&FigS1/`**: High-resolution spatial plots of FGT
- **`Fig2&FigS2&FigS3/`**: Identification of spatial cellular subtypes and their molecular clusters in FGT
- **`Fig3&FigS4&FigS5/`**: CIN heterogeneity and immune phenotypes across pathology subtypes
- **`Fig4&FigS6&FigS7/`**: Characterization of spatial niches in HGSOC
- **`Fig5&FigS8&FigS9/`**: Spatial co-localization of TME components

### script/ Directory

Bioinformatics analysis scripts organized in the order of the analysis workflow:

- **`0.Preprocess/`**: Raw data preprocessing and conversion to `.h5ad` format
- **`1.Annotation/`**: Cell type annotation
- **`2.CNV/`**: Copy number variation (CNV) inference using inferCNV
- **`3.Clustering/`**: Spatial domain clustering via CellCharter, and compartment-level clustering through neighboring composition analysis, NMF decomposition, and NMF-based clustering
- **`4.Distance/`**: Spatial enrichment metrics calculation
- **`5.Expression_analyses/`**: Differential gene expression (DEG), gene set enrichment analysis (GSEA), and gene signature scoring
- **`6.Deconvolution/`**: Tumor-associated macrophage (TAM) deconvolution
- **`7.POWER/`**: POWER predictive framework for prognosis stratification and therapy response prediction from H&E images
