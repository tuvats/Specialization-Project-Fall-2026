"""
Activity classification on WearGait-PD: which activity (Walk, Turn, Standing, Sitting, SitToStand,
TurnToSit) is a person doing in each 1-second window, from which sensors?

This is the activity-detection block of the semantic DBS controller in the problem statement: the
controller must know the activity a before it can use the healthy-like score P_H(x, a).

Stage 1, --extract (once, ~1-2 min): sliding windows over the SelfPace, HurriedPace, SelfPace_matTURN
and TUG recordings of all participants. 1 s windows every 0.5 s, labelled with the majority activity
if it covers >= 70 % of the window (mixed and unlabeled windows are dropped). Features per window:
  - every IMU: mean and SD of acceleration per axis (the mean reflects orientation to gravity),
    mean/SD of acceleration magnitude, SD of angular velocity per axis, mean/max of angular speed,
    mean roll and pitch
  - insoles: mean/SD of total force per foot, share of time each foot / both feet are on the ground
  -> results/activity/windows.pkl.gz

Stage 2, --evaluate: gradient boosting (histogram-based, handles missing sensors) with balanced class
weights, 5-fold CV with whole participants held out, for several sensor configurations - e.g. the
sternum alone, a position close to where a DBS pulse generator sits. Also: train on controls, test on
PD. -> results/activity/metrics.csv, per_class.csv, predictions.csv (out-of-fold, for the notebook)

Usage:
    .venv\\Scripts\\python code\\weargait\\activity_classification.py --extract
    .venv\\Scripts\\python code\\weargait\\activity_classification.py --evaluate
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_weargait import list_recordings  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT / "results" / "activity"
WINDOWS_PATH = OUT_DIR / "windows.pkl.gz"

FS = 100
WIN, STEP, MIN_PURITY = 100, 50, 0.7  # samples
TASKS = ["SelfPace", "HurriedPace", "SelfPace_matTURN", "TUG"]
CLASSES = ["Walk", "Turn", "Standing", "Sitting", "SitToStand", "TurnToSit"]
IMUS = ["Forehead", "Xiphoid", "LowerBack", "L_Wrist", "R_Wrist", "L_MidLatThigh", "R_MidLatThigh",
        "L_LatShank", "R_LatShank", "L_Ankle", "R_Ankle", "L_DorsalFoot", "R_DorsalFoot"]
INSOLE = ["LTotalForce", "RTotalForce", "L Foot Contact", "R Foot Contact"]

SENSOR_SETS = {
    "Sternum (implant-like)": ["Xiphoid"],
    "Lower back": ["LowerBack"],
    "Wrists": ["L_Wrist", "R_Wrist"],
    "Thighs": ["L_MidLatThigh", "R_MidLatThigh"],
    "Feet": ["L_DorsalFoot", "R_DorsalFoot"],
    "Insoles": ["insole"],
    "Trunk (sternum + lower back)": ["Xiphoid", "LowerBack"],
    "Sternum + thighs": ["Xiphoid", "L_MidLatThigh", "R_MidLatThigh"],
    "All IMUs": IMUS,
    "All IMUs + insoles": IMUS + ["insole"],
}


# ---------------------------------------------------------------- stage 1: windows and features

def imu_columns(imu: str) -> list[str]:
    return ([f"{imu}_Acc_{a}" for a in "XYZ"] + [f"{imu}_Gyr_{a}" for a in "XYZ"]
            + [f"{imu}_Roll", f"{imu}_Pitch"])


def window_features(path: Path, participant: str, group: str, task: str) -> pd.DataFrame:
    header = set(pd.read_csv(path, nrows=0).columns)
    wanted = ["GeneralEvent"] + [c for imu in IMUS for c in imu_columns(imu)] + INSOLE
    df = pd.read_csv(path, usecols=[c for c in wanted if c in header], low_memory=False)
    n = len(df)
    if n < WIN:
        return pd.DataFrame()
    starts = np.arange(0, n - WIN + 1, STEP)

    labels = df["GeneralEvent"].fillna("unlabeled").astype(str).to_numpy()
    lab_windows = sliding_window_view(labels, WIN)[starts]
    majority, purity = [], []
    for w in lab_windows:
        values, counts = np.unique(w, return_counts=True)
        majority.append(values[counts.argmax()]); purity.append(counts.max() / WIN)
    out = {"participant": participant, "group": group, "task": task, "t_start_s": starts / FS,
           "label": majority, "purity": purity}

    def windows(col: str) -> np.ndarray:
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
        return sliding_window_view(x, WIN)[starts]

    for imu in IMUS:
        acc_cols, gyr_cols = [f"{imu}_Acc_{a}" for a in "XYZ"], [f"{imu}_Gyr_{a}" for a in "XYZ"]
        if not set(acc_cols + gyr_cols) <= header:
            continue  # sensor missing in this recording -> features stay NaN
        acc = np.stack([windows(c) for c in acc_cols], axis=-1)  # windows x samples x 3
        gyr = np.stack([windows(c) for c in gyr_cols], axis=-1)
        for i, a in enumerate("XYZ"):
            out[f"{imu}|acc_{a}_mean"] = np.nanmean(acc[..., i], axis=1)
            out[f"{imu}|acc_{a}_sd"] = np.nanstd(acc[..., i], axis=1)
            out[f"{imu}|gyr_{a}_sd"] = np.nanstd(gyr[..., i], axis=1)
        acc_mag, gyr_mag = np.linalg.norm(acc, axis=-1), np.linalg.norm(gyr, axis=-1)
        out[f"{imu}|acc_mag_mean"] = np.nanmean(acc_mag, axis=1)
        out[f"{imu}|acc_mag_sd"] = np.nanstd(acc_mag, axis=1)
        out[f"{imu}|gyr_mag_mean"] = np.nanmean(gyr_mag, axis=1)
        out[f"{imu}|gyr_mag_max"] = np.nanmax(gyr_mag, axis=1)
        for angle in ("Roll", "Pitch"):
            if f"{imu}_{angle}" in header:
                out[f"{imu}|{angle.lower()}_mean"] = np.nanmean(windows(f"{imu}_{angle}"), axis=1)

    if {"LTotalForce", "RTotalForce"} <= header:
        for side in "LR":
            f = windows(f"{side}TotalForce")
            out[f"insole|{side}_force_mean"] = np.nanmean(f, axis=1)
            out[f"insole|{side}_force_sd"] = np.nanstd(f, axis=1)
    if {"L Foot Contact", "R Foot Contact"} <= header:
        lc, rc = windows("L Foot Contact") > 0.5, windows("R Foot Contact") > 0.5
        out["insole|L_contact_share"] = lc.mean(axis=1)
        out["insole|R_contact_share"] = rc.mean(axis=1)
        out["insole|both_contact_share"] = (lc & rc).mean(axis=1)

    feats = pd.DataFrame(out)
    keep = feats["label"].isin(CLASSES) & (feats["purity"] >= MIN_PURITY)
    return feats[keep].reset_index(drop=True)


def extract(workers: int = 6) -> pd.DataFrame:
    rec = list_recordings()
    rec = rec[rec["task"].isin(TASKS)]
    jobs = list(zip(rec["path"], rec["participant"], rec["group"], rec["task"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(window_features, *zip(*jobs), chunksize=4))
    windows = pd.concat([p for p in parts if len(p)], ignore_index=True)
    for col in windows.columns[6:]:
        windows[col] = windows[col].astype(np.float32)
    return windows


# ---------------------------------------------------------------- stage 2: classification

def feature_columns(windows: pd.DataFrame, sensors: list[str]) -> list[str]:
    return [c for c in windows.columns if "|" in c and c.split("|")[0] in sensors]


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                          class_weight="balanced", random_state=0)


def scores(y_true, y_pred) -> dict:
    return {"macro_f1": f1_score(y_true, y_pred, labels=CLASSES, average="macro"),
            "balanced_acc": balanced_accuracy_score(y_true, y_pred)}


def cross_validate(windows: pd.DataFrame, features: list[str], n_folds: int = 5) -> np.ndarray:
    """Out-of-fold predictions with whole participants held out."""
    X, y = windows[features].to_numpy(np.float32), windows["label"].to_numpy()
    pred = np.empty(len(windows), dtype=object)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=0)
    for train, test in cv.split(X, y, windows["participant"]):
        pred[test] = make_model().fit(X[train], y[train]).predict(X[test])
    return pred


def evaluate(windows: pd.DataFrame) -> None:
    metric_rows, class_rows, predictions = [], [], windows[["participant", "group", "task", "t_start_s", "label"]].copy()
    for name, sensors in SENSOR_SETS.items():
        feats = feature_columns(windows, sensors)
        pred = cross_validate(windows, feats)
        predictions[f"pred: {name}"] = pred
        for subset, mask in [("all", np.ones(len(windows), bool)), ("PD", windows.group == "PD"),
                             ("control", windows.group == "control")]:
            metric_rows.append({"sensors": name, "n_features": len(feats), "experiment": "all participants (CV)",
                                "test group": subset, **scores(windows.label[mask], pred[mask])})
        f1 = f1_score(windows.label, pred, labels=CLASSES, average=None)
        class_rows.append({"sensors": name, **dict(zip(CLASSES, f1))})
        print(f"  {name:30s} {len(feats):4d} features  macro-F1 {metric_rows[-3]['macro_f1']:.3f}", flush=True)

    # train on healthy controls only, test on PD (controls evaluated with CV among controls)
    controls, patients = windows[windows.group == "control"], windows[windows.group == "PD"]
    for name in ["Sternum (implant-like)", "Lower back", "All IMUs + insoles"]:
        feats = feature_columns(windows, SENSOR_SETS[name])
        model = make_model().fit(controls[feats].to_numpy(np.float32), controls["label"])
        pd_pred = model.predict(patients[feats].to_numpy(np.float32))
        ctrl_pred = cross_validate(controls.reset_index(drop=True), feats)
        metric_rows.append({"sensors": name, "n_features": len(feats), "experiment": "trained on controls",
                            "test group": "PD", **scores(patients.label, pd_pred)})
        metric_rows.append({"sensors": name, "n_features": len(feats), "experiment": "trained on controls",
                            "test group": "control", **scores(controls.label, ctrl_pred)})
        predictions.loc[patients.index, f"pred (trained on controls): {name}"] = pd_pred
        print(f"  trained on controls, {name:24s} PD macro-F1 {metric_rows[-2]['macro_f1']:.3f}", flush=True)

    pd.DataFrame(metric_rows).to_csv(OUT_DIR / "metrics.csv", index=False)
    pd.DataFrame(class_rows).to_csv(OUT_DIR / "per_class.csv", index=False)
    predictions.to_csv(OUT_DIR / "predictions.csv.gz", index=False)
    summary = pd.DataFrame(metric_rows).pivot_table(index=["experiment", "sensors"], columns="test group", values="macro_f1")
    print("\nmacro-F1:\n" + summary.round(3).to_string())
    print("\nF1 per class:\n" + pd.DataFrame(class_rows).set_index("sensors").round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.extract:
        windows = extract()
        windows.to_pickle(WINDOWS_PATH)
        print(f"{len(windows)} windows, {windows.participant.nunique()} participants, "
              f"{sum('|' in c for c in windows.columns)} features -> {WINDOWS_PATH.relative_to(PROJECT)}")
        print(pd.crosstab(windows.label, windows.group).loc[CLASSES].to_string())
    if args.evaluate:
        evaluate(pd.read_pickle(WINDOWS_PATH))


if __name__ == "__main__":
    main()
