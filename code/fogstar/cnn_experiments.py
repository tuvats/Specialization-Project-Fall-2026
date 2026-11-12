"""Run CNN detection ablations and data-augmentation experiments in the background.

Each variant is evaluated on the shared five participant folds and its
out-of-fold probabilities are saved to ``results/fogstar/cnn/<variant>__s<seed>.csv``.
Existing results are skipped, so the script can be stopped and restarted.
Notebooks 08 and 09 only read these files.

Usage (from code/fogstar):
    python cnn_experiments.py stage1            # arch x normalization grid
    python cnn_experiments.py stage2            # channels / hybrid on best stage-1 variant
    python cnn_experiments.py seeds             # 3 seeds for the best variants
    python cnn_experiments.py augment           # CNN augmentation (best variant)
    python cnn_experiments.py svm_augment       # SVM/RF with raw-signal augmentation
"""

import os
import sys
import time
from functools import partial

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import augmentation as A
from data import RESULTS_DIR, detection_dataset, to_sensor_dict
from detection import CNNDetector, detection_metrics, make_rf, make_svm, run_cv
from imu_features import extract_features

OUT = RESULTS_DIR / "cnn"
OUT.mkdir(parents=True, exist_ok=True)
COMMON = dict(max_epochs=60, patience=8)

STAGE1 = {
    "A0_baseline_nb06": dict(max_epochs=100, patience=10),  # notebook 06 configuration (first inner split)
    "A1_window_median": dict(epoch_mode="median", reduce_lr=True),
    "A2_window_ensemble": dict(epoch_mode="ensemble", reduce_lr=True),
    "A3_global_median": dict(epoch_mode="median", reduce_lr=True, norm="global"),
    "A4_stats_median": dict(epoch_mode="median", reduce_lr=True, norm="window+stats"),
    "A5_deep_window": dict(epoch_mode="median", reduce_lr=True, arch="deep", filters=32, dense_units=32),
    "A6_deep_global": dict(epoch_mode="median", reduce_lr=True, arch="deep", filters=32, dense_units=32, norm="global"),
    "A7_deep_stats": dict(epoch_mode="median", reduce_lr=True, arch="deep", filters=32, dense_units=32, norm="window+stats"),
    "A8_light_stats": dict(epoch_mode="median", reduce_lr=True, arch="light", dense_units=16, norm="window+stats"),
}


def result_path(name, seed):
    return OUT / f"{name}__s{seed}.csv"


def evaluate(name, est, seed, X, y, groups, splits, data):
    path = result_path(name, seed)
    if path.exists():
        print(f"skip {name} seed {seed}", flush=True)
        return
    print(f"== {name} seed {seed}", flush=True)
    t0 = time.perf_counter()
    p, _, folds = run_cv(est, X, y, groups, splits, fit_groups=hasattr(est, "epoch_mode"),
                         verbose=True)
    out = data[["recording", "subjectID", "t_start", "y"]].copy()
    out["p"] = p
    out.to_csv(path, index=False)
    folds.assign(variant=name, seed=seed).to_csv(OUT / f"{name}__s{seed}_folds.csv", index=False)
    m = detection_metrics(y, p)
    print(f"   AUC {m['ROC_AUC']:.3f} AP {m['average_precision']:.3f} F1 {m['F1']:.3f} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)


def summary():
    """Mean +- std over seeds of pooled metrics for every saved variant."""
    rows = []
    for path in sorted(OUT.glob("*__s*.csv")):
        if path.stem.endswith("_folds"):
            continue
        name, seed = path.stem.rsplit("__s", 1)
        r = pd.read_csv(path)
        folds = pd.read_csv(OUT / f"{path.stem}_folds.csv")
        rows.append({"variant": name, "seed": int(seed), **detection_metrics(r.y, r.p),
                     "fold_mean_AUC": folds.ROC_AUC.mean(), "minutes": folds.seconds.sum() / 60})
    return pd.DataFrame(rows)


def best_of(prefixes, metric="fold_mean_AUC"):
    s = summary()
    s = s[s.variant.str.startswith(tuple(prefixes))]
    return s.groupby("variant")[metric].mean().idxmax()


def config(name):
    for stage in (STAGE1, stage2_variants(), {}):
        if name in stage:
            return stage[name]
    raise KeyError(name)


def stage2_variants():
    path = OUT / "best_stage1.txt"
    if not path.exists():
        return {}
    base = path.read_text().strip()
    cfg = STAGE1[base]
    return {
        f"B1_{base}_mag": dict(cfg, magnitudes=True),
        f"B2_{base}_ankles": dict(cfg, sensors=("ankleL", "ankleR")),
        f"B3_{base}_back": dict(cfg, sensors=("back",)),
        f"B4_{base}_hybrid": dict(cfg, hybrid=True),
    }


# Augmentations, each a callable(X, rng). Parameters as in notebook 05 where applicable.
AUGS = {
    "rot5": partial(A.rotation, max_angle_deg=5),
    "rot15": partial(A.rotation, max_angle_deg=15),
    "jitter": partial(A.jitter, sigma_acc=0.05, sigma_gyro=0.01),
    "scaling": partial(A.scaling, sigma=0.1),
    "magwarp": partial(A.magnitude_warp, sigma=0.2),
    "timewarp": partial(A.time_warp, sigma=0.05),
}


def _random_aug(names, p=0.5):
    """CNN batch augmentation: each window gets each listed augmentation with prob. p."""
    def apply(X, rng):
        X = X.copy()
        for n in names:
            mask = rng.random(len(X)) < p
            if mask.any():
                X[mask] = AUGS[n](X[mask], seed=rng)
        return X
    return apply


def main(stage):
    data, features, X_raw, splits = detection_dataset()
    y = data["y"].to_numpy()
    groups = data["subjectID"].to_numpy()

    if stage == "stage1":
        for name, cfg in STAGE1.items():
            evaluate(name, CNNDetector(**{**COMMON, **cfg}), 0, X_raw, y, groups, splits, data)
        best = best_of([k for k in STAGE1 if k != "A0_baseline_nb06"])
        (OUT / "best_stage1.txt").write_text(best)
        print("best stage 1:", best)

    elif stage == "stage2":
        for name, cfg in stage2_variants().items():
            Xin = _HybridArray(X_raw, data[features].to_numpy()) if cfg.get("hybrid") else X_raw
            evaluate(name, CNNDetector(**{**COMMON, **cfg}), 0, Xin, y, groups, splits, data)
        best = best_of(["A", "B"])
        (OUT / "best_cnn.txt").write_text(best)
        print("best CNN:", best)

    elif stage == "seeds":
        best = (OUT / "best_cnn.txt").read_text().strip()
        for name in dict.fromkeys([best, "A0_baseline_nb06"]):
            cfg = config(name)
            Xin = _HybridArray(X_raw, data[features].to_numpy()) if cfg.get("hybrid") else X_raw
            for seed in (1, 2):
                evaluate(name, CNNDetector(**{**COMMON, **cfg, "random_state": seed}), seed,
                         Xin, y, groups, splits, data)

    elif stage == "augment":
        best = (OUT / "best_cnn.txt").read_text().strip()
        cfg = config(best)
        Xin = _HybridArray(X_raw, data[features].to_numpy()) if cfg.get("hybrid") else X_raw
        if cfg.get("hybrid"):
            raise NotImplementedError("augmentation with hybrid input would need re-extracted features")
        aug_sets = {"rot15": ["rot15"], "jitter": ["jitter"], "scaling": ["scaling"],
                    "magwarp": ["magwarp"], "timewarp": ["timewarp"],
                    "combo": ["rot15", "scaling", "jitter"]}
        for seed in (0, 1, 2):
            for aug, names in aug_sets.items():
                evaluate(f"C_{best}_aug-{aug}", CNNDetector(**{**COMMON, **cfg, "random_state": seed,
                                                               "augment": _random_aug(names)}),
                         seed, Xin, y, groups, splits, data)

    elif stage == "svm_augment":
        run_feature_augmentation(data, features, X_raw, splits)


class _HybridArray:
    """Pairs raw windows with features so run_cv can index both with the same rows."""

    def __init__(self, raw, feats):
        self.raw, self.feats = raw, feats

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, idx):
        return (self.raw[idx], self.feats[idx])


# ------------------------------------------------ feature-model augmentation
AUG_OUT = RESULTS_DIR / "augmentation"


def run_feature_augmentation(data, features, X_raw, splits, seeds=(0, 1, 2)):
    """RF/SVM trained on original + one augmented copy of the training windows.

    ``target`` "fog" augments only FoG windows (minority generator), "all" every
    window. Test windows always keep their original features.
    """
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.pipeline import make_pipeline as imb_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    AUG_OUT.mkdir(parents=True, exist_ok=True)
    y = data["y"].to_numpy()
    groups = data["subjectID"].to_numpy()
    Xf = data[features]
    rows = []

    def record(model_name, aug, target, seed, p):
        out = data[["recording", "subjectID", "t_start", "y"]].copy()
        out["p"] = p
        out.to_csv(AUG_OUT / f"{model_name}__{aug}__{target}__s{seed}.csv", index=False)
        m = detection_metrics(y, p)
        print(f"{model_name} {aug} {target} s{seed}: AUC {m['ROC_AUC']:.3f} "
              f"AP {m['average_precision']:.3f} F1 {m['F1']:.3f}", flush=True)

    makers = {"svm": make_svm, "rf": make_rf}
    for model_name, maker in makers.items():
        if not (AUG_OUT / f"{model_name}__none__none__s0.csv").exists():
            p, _, _ = run_cv(maker(), Xf, y, groups, splits)
            record(model_name, "none", "none", 0, p)
        for aug in AUGS:
            for target in ("fog", "all"):
                for seed in seeds:
                    if (AUG_OUT / f"{model_name}__{aug}__{target}__s{seed}.csv").exists():
                        continue
                    p = np.full(len(y), np.nan)
                    for fold, (train, test) in enumerate(splits, start=1):
                        sel = train[y[train] == 1] if target == "fog" else train
                        aug_raw = AUGS[aug](X_raw[sel], seed=1000 * seed + fold)
                        aug_feat = extract_features(to_sensor_dict(aug_raw))[features]
                        X_train = pd.concat([Xf.iloc[train], aug_feat], ignore_index=True)
                        y_train = np.r_[y[train], y[sel]]
                        model = maker(random_state=seed).fit(X_train, y_train)
                        p[test] = model.predict_proba(Xf.iloc[test])[:, 1]
                    record(model_name, aug, target, seed, p)

    # Feature-level resampling for the SVM, with a matched no-resampling control.
    resamplers = {
        "control": None,
        "ros": lambda s: RandomOverSampler(random_state=s),
        "smote": lambda s: SMOTE(k_neighbors=5, random_state=s),
    }
    for name, make in resamplers.items():
        for seed in seeds:
            if (AUG_OUT / f"svm__{name}__resample__s{seed}.csv").exists():
                continue
            steps = [SimpleImputer(strategy="median"), StandardScaler()]
            if make is not None:
                steps.append(make(seed))
            # Resampled data is already balanced, so class weights only for the control.
            steps.append(SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                             class_weight="balanced" if make is None else None,
                             random_state=seed))
            p, _, _ = run_cv(imb_pipeline(*steps), Xf, y, groups, splits)
            record("svm", name, "resample", seed, p)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        main(stage)
