# Figures: Fig. 6; Extended Data Fig. 10
# Infer continuous patch PCD niche scores and slide POWER scores using UNI and the supplied MLP.

import argparse
from pathlib import Path


def is_background(region, threshold=240):
    """Apply the archival mean-RGB background filter."""
    return region.avg() >= threshold


def crop_and_save(file_path, sample_id, output_dir, tile_size, rgb_threshold=240, output_size=1120):
    import pyvips
    image = pyvips.Image.new_from_file(str(file_path), access="random")
    if image.hasalpha():
        image = image.flatten(background=[255] * (image.bands - 1))
    if image.interpretation != "srgb":
        image = image.colourspace("srgb")
    output_dir = Path(output_dir) / sample_id
    output_dir.mkdir(parents=True, exist_ok=True)
    patches = []
    for top in range(0, image.height - tile_size + 1, tile_size):
        for left in range(0, image.width - tile_size + 1, tile_size):
            crop = image.crop(left, top, tile_size, tile_size)
            if is_background(crop, rgb_threshold):
                continue
            output_path = output_dir / f"{sample_id}_image_{left // tile_size}_{top // tile_size}.png"
            crop.resize(output_size / tile_size).write_to_file(str(output_path))
            patches.append(output_path)
    return patches


def load_predictor(path, device="cpu"):
    """Load the fitted training scaler and the matched regression head together."""
    import torch
    from torch import nn

    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck.get("input_size") != 1024 or not ck.get("scale_x") or ck.get("score") != "mean"
            or ck.get("cfg", {}).get("hidden") != (128,) or ck["cfg"].get("log_y")):
        raise ValueError("Expected the revised POWER checkpoint with training statistics. "
                         "Update model/PREDICT_MODEL.pth and this script together.")
    mean, scale = ck["mean"], ck["scale"]
    if (mean.shape != (1024,) or scale.shape != (1024,) or not torch.isfinite(mean).all()
            or not torch.isfinite(scale).all() or not (scale > 0).all()):
        raise ValueError("Invalid UNI feature standardization parameters.")
    head = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(ck["cfg"]["dropout"]),
                         nn.Linear(128, 1))
    head.load_state_dict(ck["state_dict"], strict=True)
    head.to(device).eval()
    mean, scale = mean.to(device), scale.to(device)

    @torch.inference_mode()
    def predict(features):
        if features.ndim != 2 or features.shape[1] != 1024:
            raise ValueError("Expected a batch of 1024-dimensional UNI embeddings.")
        # Match StandardScaler.transform on float32 inputs, rounding after each step.
        z = features.to(device=device, dtype=torch.float32).clone()
        z.sub_(mean).div_(scale)
        # Training targets are percentage points. Report continuous scores in fraction units.
        return head(z).squeeze(1).clamp_min(0) / 100.0

    return predict


def summarize_predictions(sample_ids, predictions):
    """Average retained patch scores per slide. A slide without tissue has no score."""
    import pandas as pd
    grouped = predictions.groupby("Image_ID")["pred_pcd_proportion"]
    return pd.DataFrame({
        "sample_name": sample_ids,
        "n_patches": grouped.size().reindex(sample_ids, fill_value=0).to_numpy(),
        "pred_pcd_score": grouped.mean().reindex(sample_ids).to_numpy(),
    })


def run(args):
    import pandas as pd
    import torch
    from torchvision import transforms
    import timm
    from PIL import Image, PngImagePlugin
    from tqdm import tqdm

    slides = [args.WSI_path] if args.WSI_path.is_file() else sorted(
        p for p in args.WSI_path.iterdir() if p.is_file() and p.suffix.lower() in {".svs", ".tif", ".tiff", ".ndpi", ".mrxs"})
    if not slides:
        raise ValueError("No supported slide files found.")
    sample_ids = [p.stem for p in slides]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Slide filenames must have distinct stems.")
    args.out_path.mkdir(parents=True, exist_ok=True)
    # Use only patches created for this run, preserving complete sample IDs.
    patches = [(sample_id, patch) for slide, sample_id in zip(slides, sample_ids)
               for patch in crop_and_save(slide, sample_id, args.img_path, args.cropped_patch_size, args.filter_RGB)]
    if not patches:
        empty = pd.DataFrame(columns=["file_name", "Image_ID"])
        empty.assign(feature_vector=[]).to_csv(args.out_path / "PATCH_EMBEDDING.csv", index=False)
        empty["pred_pcd_proportion"] = pd.Series(dtype=float)
        empty.to_csv(args.out_path / "PRED_PCD_PROPORTION.csv", index=False)
        summarize_predictions(sample_ids, empty).to_csv(args.out_path / "PRED_PCD_SCORE.csv", index=False)
        return

    device = torch.device(args.device)
    encoder = timm.create_model("vit_large_patch16_224", img_size=224, patch_size=16,
                               init_values=1e-5, num_classes=0, dynamic_img_size=True)
    encoder.load_state_dict(torch.load(args.local_dir / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
    encoder.to(device).eval()
    predictor = load_predictor(args.prediction_model_path, device)
    transform = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                                    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 ** 2
    # Stream unstandardized embeddings to disk; do not keep all WSI features in memory.
    import csv
    records = []
    with torch.inference_mode(), (args.out_path / "PATCH_EMBEDDING.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_name", "Image_ID", "feature_vector"])
        for sample_id, patch in tqdm(patches, desc="UNI / POWER inference"):
            with Image.open(patch) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            embedding = encoder(tensor)
            value = predictor(embedding).item()
            writer.writerow([patch.name, sample_id, embedding[0].cpu().tolist()])
            records.append((patch.name, sample_id, value))
    predictions = pd.DataFrame(records, columns=["file_name", "Image_ID", "pred_pcd_proportion"])
    predictions.to_csv(args.out_path / "PRED_PCD_PROPORTION.csv", index=False)
    summarize_predictions(sample_ids, predictions).to_csv(args.out_path / "PRED_PCD_SCORE.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Compute POWER slide scores using local UNI weights.")
    parser.add_argument("--local_dir", type=Path, required=True, help="Authorized UNI directory containing pytorch_model.bin.")
    parser.add_argument("--prediction_model_path", type=Path, default=Path(__file__).resolve().parents[2] / "model" / "PREDICT_MODEL.pth")
    parser.add_argument("--WSI_path", type=Path, required=True, help="A WSI file or directory.")
    parser.add_argument("--cropped_patch_size", type=int, default=3000, help="3000 at 20x; 5000 at 40x, following the manuscript.")
    parser.add_argument("--img_path", type=Path, default=Path("results/power/patches"))
    parser.add_argument("--out_path", type=Path, default=Path("results/power"))
    parser.add_argument("--filter_RGB", type=int, default=240, help="Mean RGB cutoff; manuscript TCIA analysis uses 230.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    args = parser.parse_args()
    if args.cropped_patch_size <= 0:
        parser.error("--cropped_patch_size must be positive")
    run(args)


if __name__ == "__main__":
    main()
