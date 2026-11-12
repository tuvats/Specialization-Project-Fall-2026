"""Nested 80 %-sensitivity thresholds for the improved detectors (notebook 10).

For every outer fold of the shared detection folds, each detector is refitted
with an inner GroupKFold(4) over the TRAINING participants only. The inner
out-of-fold probabilities of the training windows give the threshold at which
80 % of the training FoG windows are detected; that threshold is then applied
to the outer test fold. This is the procedure of notebook 06_fog_detection and
``detection.run_cv(inner_threshold=True)``, extended to the seed-averaged and
ensembled detectors. Test participants never influence their own threshold.

Usage (each stage is resumable; finished inner folds are cached):
    python nested_thresholds.py svm svm_rot15 cnn combine
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

from cnn_experiments import AUGS, COMMON, OUT as CNN_OUT, config
from data import RESULTS_DIR, detection_dataset, to_sensor_dict
from detection import CNNDetector, fog_probability, make_svm, threshold_for_sensitivity
from imu_features import extract_features

NEST = RESULTS_DIR / "nested"
NEST.mkdir(parents=True, exist_ok=True)
SEEDS = (0, 1, 2)
BEST_CNN = (CNN_OUT / "best_cnn.txt").read_text().strip()


def inner_path(model, seed, fold):
    return NEST / f"{model}__s{seed}__f{fold}.csv"


def run_inner(model, seed, data, features, X_raw, splits):
    y = data["y"].to_numpy()
    groups = data["subjectID"].to_numpy()
    Xf = data[features]
    for fold, (train, _) in enumerate(splits, start=1):
        path = inner_path(model, seed, fold)
        if path.exists():
            continue
        t0 = time.perf_counter()
        p = np.full(len(train), np.nan)
        for j, (itr, ite) in enumerate(GroupKFold(4).split(train, y[train], groups[train]), start=1):
            tr, te = train[itr], train[ite]
            if model == "svm":
                m = make_svm().fit(Xf.iloc[tr], y[tr])
                p[ite] = fog_probability(m, Xf.iloc[te])
            elif model == "svm_rot15":
                aug_raw = AUGS["rot15"](X_raw[tr], seed=1000 * seed + 10 * fold + j)
                aug_feat = extract_features(to_sensor_dict(aug_raw))[features]
                X_tr = pd.concat([Xf.iloc[tr], aug_feat], ignore_index=True)
                m = make_svm(random_state=seed).fit(X_tr, np.r_[y[tr], y[tr]])
                p[ite] = fog_probability(m, Xf.iloc[te])
            elif model == "cnn":
                est = CNNDetector(**{**COMMON, **config(BEST_CNN), "random_state": seed})
                est.fit(X_raw[tr], y[tr], groups=groups[tr])
                p[ite] = fog_probability(est, X_raw[te])
            else:
                raise ValueError(model)
        assert np.isfinite(p).all()
        pd.DataFrame({"row": train, "p": p}).to_csv(path, index=False)
        print(f"{model} seed {seed} fold {fold}: {time.perf_counter() - t0:.0f} s", flush=True)


def load_inner(model, seeds, fold):
    ps = [pd.read_csv(inner_path(model, s, fold)) for s in seeds]
    for d in ps[1:]:
        assert (d["row"].to_numpy() == ps[0]["row"].to_numpy()).all()
    return ps[0]["row"].to_numpy(), np.mean([d["p"].to_numpy() for d in ps], axis=0)


def combine(data, splits):
    y = data["y"].to_numpy()
    detectors = {
        "SVM": [("svm", (0,))],
        "SVM rot15": [("svm_rot15", SEEDS)],
        "CNN": [("cnn", SEEDS)],
        "SVM + CNN": [("svm", (0,)), ("cnn", SEEDS)],
        "SVM rot15 + CNN": [("svm_rot15", SEEDS), ("cnn", SEEDS)],
    }
    out = data[["recording", "subjectID", "t_start", "y"]].copy()
    rows = []
    for name, parts in detectors.items():
        thr = np.full(len(y), np.nan)
        for fold, (train, test) in enumerate(splits, start=1):
            inner = []
            for model, seeds in parts:
                rows_, p = load_inner(model, seeds, fold)
                assert (rows_ == train).all()
                inner.append(p)
            t = threshold_for_sensitivity(y[train], np.mean(inner, axis=0))
            thr[test] = t
            rows.append({"detector": name, "fold": fold, "threshold": t})
        out[f"thr80_{name}"] = thr
    out.to_csv(RESULTS_DIR / "detection_nested_thresholds.csv", index=False)
    print(pd.DataFrame(rows).pivot(index="detector", columns="fold", values="threshold").round(3))


if __name__ == "__main__":
    data, features, X_raw, splits = detection_dataset()
    for stage in sys.argv[1:]:
        if stage == "combine":
            combine(data, splits)
        elif stage == "svm":
            run_inner("svm", 0, data, features, X_raw, splits)
        else:
            for seed in SEEDS:
                run_inner(stage, seed, data, features, X_raw, splits)
