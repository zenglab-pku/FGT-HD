# Figures: Fig. 6; Extended Data Fig. 10
# Infer patch PCD values and slide POWER scores using UNI and the supplied MLP.

import argparse
from pathlib import Path


def is_background(region, threshold=240):
    """Apply the archival mean-RGB background filter."""
    return region.avg() > threshold


def crop_and_save(file_path, sample_id, output_dir, tile_size, rgb_threshold=240, output_size=1120):
    import pyvips
    image = pyvips.Image.new_from_file(str(file_path), access="sequential")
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


def summarize_predictions(sample_ids, predictions, threshold=0.20):
    """Compute the fraction of retained patches above the PCD-positivity cutoff.

    The MLP predicts a PCD niche proportion in [0, 1], so the manuscript's 20%
    cutoff corresponds to 0.20 on this scale.
    """
    import pandas as pd
    rows = []
    for sample_id in sample_ids:
        values = predictions.loc[predictions["Image_ID"].eq(sample_id), "pred_pcd_proportion"]
        rows.append({"sample_name": sample_id, "n_patches": len(values),
                     "pred_pcd_score": float((values > threshold).mean()) if len(values) else float("nan")})
    return pd.DataFrame(rows)


def run(args):
    import numpy as np
    import pandas as pd
    import torch
    from torchvision import transforms
    import timm
    from PIL import Image, PngImagePlugin
    from tqdm import tqdm

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(1024, 256)
            self.fc2 = torch.nn.Linear(256, 64)
            self.fc3 = torch.nn.Linear(64, 1)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            return torch.relu(self.fc3(x))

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
        empty = pd.DataFrame(columns=["Image_ID", "pred_pcd_proportion"])
        summarize_predictions(sample_ids, empty, args.prediction_threshold).to_csv(args.out_path / "PRED_PCD_SCORE.csv", index=False)
        return

    device = torch.device(args.device)
    encoder = timm.create_model("vit_large_patch16_224", img_size=224, patch_size=16,
                               init_values=1e-5, num_classes=0, dynamic_img_size=True)
    encoder.load_state_dict(torch.load(args.local_dir / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
    encoder.to(device).eval()
    predictor = MLP()
    predictor.load_state_dict(torch.load(args.prediction_model_path, map_location="cpu", weights_only=True), strict=True)
    predictor.to(device).eval()
    transform = transforms.Compose([transforms.Resize(224), transforms.ToTensor(),
                                    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 ** 2
    records = []
    with torch.inference_mode():
        for sample_id, patch in tqdm(patches, desc="UNI / POWER inference"):
            with Image.open(patch) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            embedding = encoder(tensor)
            value = predictor(embedding).item()
            records.append({"file_name": patch.name, "Image_ID": sample_id,
                            "feature_vector": embedding.squeeze(0).cpu().numpy().tolist(),
                            "pred_pcd_proportion": value})
    predictions = pd.DataFrame(records)
    predictions[["file_name", "Image_ID", "feature_vector"]].to_csv(args.out_path / "PATCH_EMBEDDING.csv", index=False)
    predictions.drop(columns="feature_vector").to_csv(args.out_path / "PRED_PCD_PROPORTION.csv", index=False)
    summarize_predictions(sample_ids, predictions, args.prediction_threshold).to_csv(args.out_path / "PRED_PCD_SCORE.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Compute POWER slide scores using local UNI weights.")
    parser.add_argument("--local_dir", type=Path, required=True, help="Authorized UNI directory containing pytorch_model.bin.")
    parser.add_argument("--prediction_model_path", type=Path, default=Path("model/PREDICT_MODEL.pth"))
    parser.add_argument("--WSI_path", type=Path, required=True, help="A WSI file or directory.")
    parser.add_argument("--cropped_patch_size", type=int, default=3000, help="3000 at 20x; 5000 at 40x, following the manuscript.")
    parser.add_argument("--img_path", type=Path, default=Path("results/power/patches"))
    parser.add_argument("--out_path", type=Path, default=Path("results/power"))
    parser.add_argument("--filter_RGB", type=int, default=240, help="Mean RGB cutoff; manuscript TCIA analysis uses 230.")
    parser.add_argument("--prediction_threshold", type=float, default=0.20,
                        help="PCD-positivity cutoff on the predicted proportion; the manuscript's 20% cutoff is 0.20.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda.")
    args = parser.parse_args()
    if args.cropped_patch_size <= 0:
        parser.error("--cropped_patch_size must be positive")
    run(args)


if __name__ == "__main__":
    main()
