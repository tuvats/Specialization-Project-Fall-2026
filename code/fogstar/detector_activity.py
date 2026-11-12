"""Activity-aware FoG detectors for the full pipeline (notebook 18).

The SVM gets the 97 features plus the predicted activity probabilities of the
context-based activity classifier of notebook 17 (condition D2). Two versions:
``svm_act`` (no augmentation) and ``svm_rot15_act`` (one rotated copy of each
training window, as in notebook 09; the copy keeps the predicted activity of its
original window). Both are combined with the CNN of notebook 08 by averaging.

Leakage rules
* Outer fold k: the activity classifier for the test participants is trained on
  the training participants only; training windows get out-of-fold activity
  predictions from an inner GroupKFold(4) (``extensions.detection_activity_probs``).
* Nested 80 %-sensitivity thresholds: the detector is refitted on the same inner
  GroupKFold(4) of the training participants (as ``nested_thresholds.py``) using
  the training windows' out-of-fold activity predictions. GroupKFold is
  deterministic, so these inner groups are the ones used for the activity
  predictions. The test participants never influence their threshold.

Usage (resumable): python detector_activity.py outer inner combine
"""

import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

import extensions as E
from cnn_experiments import AUGS
from data import RESULTS_DIR, detection_dataset, full_table, to_sensor_dict
from detection import fog_probability, make_svm, threshold_for_sensitivity
from imu_features import extract_features
from nested_thresholds import NEST, inner_path, load_inner

OUT = RESULTS_DIR / "detector_activity"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (0, 1, 2)
MODELS = {"svm_act": (False, (0,)), "svm_rot15_act": (True, SEEDS)}


def setup():
    table, features, _ = full_table()
    ctx = E.context_features(table, features, blocks=((1, 4), (5, 8), (9, 16)))
    data, _, X_raw, splits = detection_dataset()
    keep = ((table["fog_share"] > 0.5) | (table["fog_share"] == 0)).to_numpy()
    data = pd.concat([data, ctx[keep].reset_index(drop=True)], axis=1)
    path = OUT / "activity_probs.pkl"
    if path.exists():
        ap = pickle.loads(path.read_bytes())
    else:
        ap = E.detection_activity_probs(data, features + list(ctx.columns), splits)
        path.write_bytes(pickle.dumps(ap))
    return data, features, X_raw, splits, ap


def fit_predict(data, features, X_raw, tr, te, probs, augment, seed, aug_seed):
    """SVM on features + activity probabilities; optional rotated copy of the training windows."""
    act_cols = list(probs.columns)
    X_tr = pd.concat([data.iloc[tr][features].reset_index(drop=True),
                      probs.loc[tr].reset_index(drop=True)], axis=1)
    y = data["y"].to_numpy()
    y_tr = y[tr]
    if augment:
        aug = extract_features(to_sensor_dict(AUGS["rot15"](X_raw[tr], seed=aug_seed)))[features]
        aug = pd.concat([aug.reset_index(drop=True), probs.loc[tr, act_cols].reset_index(drop=True)], axis=1)
        X_tr, y_tr = pd.concat([X_tr, aug], ignore_index=True), np.r_[y_tr, y_tr]
    X_te = pd.concat([data.iloc[te][features].reset_index(drop=True),
                      probs.loc[te].reset_index(drop=True)], axis=1)
    model = make_svm(random_state=seed).fit(X_tr, y_tr)
    return fog_probability(model, X_te)


def run_outer(data, features, X_raw, splits, ap):
    for name, (augment, seeds) in MODELS.items():
        for seed in seeds:
            path = OUT / f"{name}__s{seed}.csv"
            if path.exists():
                continue
            t0 = time.perf_counter()
            p = np.full(len(data), np.nan)
            for k, (train, test) in enumerate(splits, start=1):
                probs = pd.concat([ap[k][0], ap[k][1]]).astype(float)
                p[test] = fit_predict(data, features, X_raw, train, test, probs, augment, seed, 1000 * seed + k)
            assert np.isfinite(p).all()
            out = data[["recording", "subjectID", "t_start", "y"]].copy()
            out["p"] = p
            out.to_csv(path, index=False)
            print(f"outer {name} seed {seed}: {time.perf_counter() - t0:.0f} s", flush=True)


def run_inner(data, features, X_raw, splits, ap):
    y = data["y"].to_numpy()
    groups = data["subjectID"].to_numpy()
    for name, (augment, seeds) in MODELS.items():
        for seed in seeds:
            for k, (train, _) in enumerate(splits, start=1):
                path = inner_path(name, seed, k)
                if path.exists():
                    continue
                t0 = time.perf_counter()
                probs = ap[k][0].astype(float)          # out-of-fold activity for training windows
                p = np.full(len(train), np.nan)
                for j, (itr, ite) in enumerate(GroupKFold(4).split(train, y[train], groups[train]), start=1):
                    p[ite] = fit_predict(data, features, X_raw, train[itr], train[ite], probs, augment, seed,
                                         1000 * seed + 10 * k + j)
                assert np.isfinite(p).all()
                pd.DataFrame({"row": train, "p": p}).to_csv(path, index=False)
                print(f"inner {name} seed {seed} fold {k}: {time.perf_counter() - t0:.0f} s", flush=True)


def combine(data, splits):
    y = data["y"].to_numpy()
    detectors = {
        "SVM act": [("svm_act", (0,))],
        "SVM rot15 act": [("svm_rot15_act", SEEDS)],
        "SVM act + CNN": [("svm_act", (0,)), ("cnn", SEEDS)],
        "SVM rot15 act + CNN": [("svm_rot15_act", SEEDS), ("cnn", SEEDS)],
    }
    outer = {"svm_act": np.mean([pd.read_csv(OUT / "svm_act__s0.csv")["p"] for _ in (0,)], axis=0),
             "svm_rot15_act": np.mean([pd.read_csv(OUT / f"svm_rot15_act__s{s}.csv")["p"] for s in SEEDS], axis=0),
             "cnn": pd.read_csv(RESULTS_DIR / "detection_oof_cnn_best.csv")["p"].to_numpy()}
    out = data[["recording", "subjectID", "t_start", "y"]].copy()
    rows = []
    for name, parts in detectors.items():
        out[f"p_{name}"] = np.mean([outer[m] for m, _ in parts], axis=0)
        thr = np.full(len(y), np.nan)
        for k, (train, test) in enumerate(splits, start=1):
            inner = []
            for model, seeds in parts:
                rows_, p = load_inner(model, seeds, k)
                assert (rows_ == train).all()
                inner.append(p)
            thr[test] = threshold_for_sensitivity(y[train], np.mean(inner, axis=0))
            rows.append({"detector": name, "fold": k, "threshold": thr[test][0]})
        out[f"thr80_{name}"] = thr
    out.to_csv(RESULTS_DIR / "detection_activity_aware.csv", index=False)
    print(pd.DataFrame(rows).pivot(index="detector", columns="fold", values="threshold").round(3))


if __name__ == "__main__":
    data, features, X_raw, splits, ap = setup()
    for stage in sys.argv[1:]:
        {"outer": lambda: run_outer(data, features, X_raw, splits, ap),
         "inner": lambda: run_inner(data, features, X_raw, splits, ap),
         "combine": lambda: combine(data, splits)}[stage]()
