# POWER checkpoint

`PREDICT_MODEL.pth` contains the MLP weights and training-set standardization parameters. The retained architecture maps 1024 UNI features to 128 hidden units with ReLU and dropout (0.3), then one linear output.

The head was trained against the PCD niche proportion of each patch in percentage points. The inference script clips negative predictions to zero and divides by 100 to obtain the patch score. The slide POWER score is the mean score across retained patches.

This is not a UNI encoder. Obtain authorized UNI weights independently and place `pytorch_model.bin` in a local directory passed via `--local_dir`. UNI weights are not redistributed here.

## Usage

Install libvips with support for your slide format, then run from the repository root:

```bash
python -m pip install torch torchvision timm pandas Pillow pyvips tqdm
python scripts/08_power/predict_pcd_from_histology.py \
  --local_dir /path/to/UNI \
  --WSI_path /path/to/slide.svs
```
