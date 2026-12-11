# Figures: Extended Data Fig. 2c
# Calculate differential expression between cellular compartments.

import scanpy as sc
import pandas as pd
from pathlib import Path
import numpy as np
import gc


adata = sc.read_h5ad("data/h5ad/100samples_before_clustering.h5ad")
obs = pd.read_csv("data/h5ad/100samples_integrated_obs.csv", index_col=0)
obs = obs[obs["nUMI"]>=20].copy()
filter_obs = obs[~obs["CN_10"].isna()].copy()

filter_adata = adata[filter_obs.index].copy()
filter_adata.obs = filter_obs.copy()

del adata
gc.collect()

filter_adata.layers["counts"] = filter_adata.X.copy()
sc.pp.normalize_total(filter_adata, target_sum=1e4)
sc.pp.log1p(filter_adata)

sc.tl.rank_genes_groups(filter_adata, 'CN_10', method='t-test')
results = filter_adata.uns['rank_genes_groups']
groups = results['names'].dtype.names


for group in groups:

    df = pd.DataFrame({
        'names': results['names'][group],
        'scores': results['scores'][group],
        'pvals': results['pvals'][group],
        'pvals_adj': results['pvals_adj'][group],
        'logfoldchanges': results['logfoldchanges'][group]
    })


    df.to_csv(f'data/neighbor/CN/DEG/group_{group}.csv', index=False)

