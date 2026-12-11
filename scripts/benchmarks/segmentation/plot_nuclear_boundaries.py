# Figures: Supplementary Fig. 1d
# Overlay nuclear segmentation boundaries on H&E images.

import anndata as ad
import numpy as np
import tifffile
import matplotlib.pyplot as plt
from pathlib import Path
from time import perf_counter
from skimage.segmentation import find_boundaries


_last_step_time = perf_counter()


def log_step(message):
    global _last_step_time
    now = perf_counter()
    print(f"[{now:.1f}s | +{now - _last_step_time:.1f}s] {message}", flush=True)
    _last_step_time = now


def ensure_rgb(img):
    img = np.asarray(img)
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.ndim == 3 and img.shape[-1] == 4:
        return img[..., :3]
    if img.ndim == 3 and img.shape[-1] == 3:
        return img
    raise ValueError(f"Unsupported image shape: {img.shape}")


def normalize_for_display(img):
    img = img.astype(np.float32)
    p1, p99 = np.percentile(img, [1, 99.8])
    img = np.clip((img - p1) / max(p99 - p1, 1e-6), 0, 1)
    return img


def read_he_crop(source_tif, bbox):
    x0, y0, x1, y1 = bbox

    try:
        log_step(f"Trying tifffile.memmap for H&E crop: {source_tif}")
        arr = tifffile.memmap(source_tif)
        crop = np.asarray(arr[y0:y1, x0:x1])
        log_step(f"Read H&E crop by memmap: shape={crop.shape}, dtype={crop.dtype}")
    except Exception:
        log_step("memmap failed; falling back to tifffile.imread full image")
        img = tifffile.imread(source_tif)
        crop = img[y0:y1, x0:x1]
        log_step(f"Read H&E crop by full imread fallback: shape={crop.shape}, dtype={crop.dtype}")

    return ensure_rgb(crop)


h5ad_path = Path(
    "data/segmented_hd/"
    "prob0p01_nms0p3/S83/"
    "S83__prob0p01_nms0p3__stardist_cell_2um_aggregated.h5ad"
)

downsample = 2
boundary_color = np.array([1.0, 0.95, 0.05])
boundary_alpha = 0.75
show_centroids = False
centroid_alpha = 0.75

log_step(f"Reading h5ad: {h5ad_path}")
adata = ad.read_h5ad(h5ad_path)
log_step(f"Loaded adata: shape={adata.shape}, n_obs={adata.n_obs}, n_vars={adata.n_vars}")

label_tif_path = Path(adata.uns["label_tif_path"])
source_tif_path = Path(adata.uns["source_tif"])

log_step(f"Reading label tif: {label_tif_path}")
labels = tifffile.imread(label_tif_path)
log_step(f"Loaded labels: shape={labels.shape}, dtype={labels.dtype}, max_label={int(labels.max())}")

bbox_dict = adata.uns["crop_bbox_fullres"]
bbox = (
    int(bbox_dict["x0"]),
    int(bbox_dict["y0"]),
    int(bbox_dict["x1"]),
    int(bbox_dict["y1"]),
)

log_step(f"Reading H&E crop from source tif: {source_tif_path}")
he_crop = read_he_crop(source_tif_path, bbox)

log_step("Filtering labels to cells present in adata.obs['stardist_label']")
valid_labels = set(adata.obs["stardist_label"].astype(int).to_numpy())
labels_keep = labels.copy()
labels_keep[~np.isin(labels_keep, list(valid_labels))] = 0
log_step(f"Filtered labels: valid_cells={len(valid_labels)}, remaining_pixels={(labels_keep > 0).sum()}")

log_step(f"Downsampling labels and H&E by factor {downsample}")
labels_small = labels_keep[::downsample, ::downsample]
he_small = he_crop[::downsample, ::downsample]
log_step(f"Downsampled arrays: labels_small={labels_small.shape}, he_small={he_small.shape}")

log_step("Normalizing H&E for display")
he_small = normalize_for_display(he_small)

log_step("Computing cell boundaries")
boundaries = find_boundaries(labels_small, mode="outer")
log_step(f"Computed boundaries: boundary_pixels={boundaries.sum()}")

log_step("Blending boundaries onto H&E")
overlay = he_small.copy()
overlay[boundaries] = (
    (1 - boundary_alpha) * overlay[boundaries]
    + boundary_alpha * boundary_color
)

out_png = h5ad_path.with_name(h5ad_path.stem + "_HE_boundary_overlay_fast.png")

log_step("Creating matplotlib figure")
fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(overlay)

if show_centroids:
    log_step("Adding cell centroid scatter")
    x0, y0 = bbox[0], bbox[1]
    coords = adata.obsm["spatial"]
    x_crop = (coords[:, 0] - x0) / downsample
    y_crop = (coords[:, 1] - y0) / downsample
    ax.scatter(x_crop, y_crop, s=0.5, c="cyan", alpha=centroid_alpha)

ax.axis("off")
ax.set_title(f"{adata.uns.get('sample', h5ad_path.stem)} | {adata.uns.get('parameter_tag', '')}")
fig.tight_layout()
log_step(f"Saving figure: {out_png}")
fig.savefig(out_png, dpi=900, bbox_inches="tight")
plt.close(fig)
log_step("Finished")

print("saved:", out_png)
