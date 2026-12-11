# POWER checkpoint

`PREDICT_MODEL.pth` is an MLP state dictionary with fc1/fc2/fc3 parameters. The retained architecture maps 1024 UNI features to 256, then 64, then one ReLU output.

The head was trained against the PCD niche proportion of each patch, so its output is a proportion in [0, 1]. The manuscript's 20% PCD-positivity cutoff is therefore 0.20 on this scale, which is the default of `--prediction_threshold` in `scripts/08_power/predict_pcd_from_histology.py`.

This is not a UNI encoder. Obtain authorized UNI weights independently and place `pytorch_model.bin` in a local directory passed via `--local_dir`. UNI weights are not redistributed here.
