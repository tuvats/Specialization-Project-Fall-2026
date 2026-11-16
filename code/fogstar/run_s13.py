"""Supplementary S13: our CNN with the choices of Borzi et al. (2025), evaluated as notebook 06.

python run_s13.py   (resumable; results in results/fogstar/cnn/S13_*__s<seed>.csv)
"""
import os
import sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from cnn_experiments import COMMON, config, evaluate
from data import detection_dataset
from detection import CNNDetector

BASE = config("B1_A2_window_ensemble_mag")                      # our best CNN (notebook 06)
BORZI = dict(arch="borzi", dropout=0.4, dense_units=48, learning_rate=8e-3, weight_decay=4e-4, batch_size=64)
GYRO_L = dict(sensors=("ankleL",), kinds=("gyro",), magnitudes=False)
VARIANTS = {
    "S13_V1_gyroL_window": {**BASE, **GYRO_L},
    "S13_V2_gyroL_mean": {**BASE, **GYRO_L, "norm": "mean"},
    "S13_V3_borzi_gyroL_mean": {**BASE, **GYRO_L, **BORZI, "norm": "mean"},
    "S13_V4_borzi_all_window": {**BASE, **BORZI},
}

if __name__ == "__main__":
    data, features, X_raw, splits = detection_dataset()
    y, groups = data["y"].to_numpy(), data["subjectID"].to_numpy()
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    for seed in seeds:
        for name, cfg in VARIANTS.items():
            evaluate(name, CNNDetector(**{**COMMON, **cfg, "random_state": seed}), seed, X_raw, y, groups, splits, data)
