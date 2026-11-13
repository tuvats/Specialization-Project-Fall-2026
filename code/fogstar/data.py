"""Shared FoG-STAR data access: feature table, raw windows, episodes and folds.

All notebooks from 07 onwards load data through this module so that windows,
labels and participant folds are identical everywhere. Windows are cut exactly
as in notebook 02 (2 s, 0.5 s step, never crossing a recording), and every
function checks alignment with ``results/fogstar/windows_features.csv``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "FoG-STAR"
RESULTS_DIR = ROOT / "results" / "fogstar"

FS = 60
WIN, STEP = 2 * FS, FS // 2
SENSORS = ("ankleL", "ankleR", "back", "wrist")
KINDS = ("acc", "gyro")
AXES = ("x", "y", "z")
SIGNAL_COLUMNS = [f"{s}_{k}_{a}" for s in SENSORS for k in KINDS for a in AXES]
SEVERITY_NAMES = {1: "shuffling", 2: "trembling", 3: "akinesia"}

INFO_COLUMNS = ["recording", "subjectID", "taskID", "t_start", "t_end", "activity",
                "activity_name", "purity", "fog_share", "fog_at_end", "time_to_onset_s",
                "fog_label"]

_RAW_CACHE = RESULTS_DIR / "raw_windows.npz"
_META_CACHE = RESULTS_DIR / "window_meta.csv"
_FOLDS = RESULTS_DIR / "folds.csv"


def load_table():
    """Feature table from notebook 02 and the list of its feature columns."""
    table = pd.read_csv(RESULTS_DIR / "windows_features.csv")
    features = [c for c in table.columns if c not in INFO_COLUMNS]
    return table, features


def load_sensor_data():
    fog_star = pd.read_csv(DATA_DIR / "sensor_data.csv")
    fog_star["recording"] = fog_star.groupby(["subjectID", "sessionID", "taskID"]).ngroup()
    return fog_star


def _episodes(fog_star):
    """Global episode id per sample (-1 outside FoG); episodes never cross recordings."""
    fog = fog_star["fog"].to_numpy().astype(int)
    rec = fog_star["recording"].to_numpy()
    start = (fog == 1) & ((np.r_[0, fog[:-1]] == 0) | (np.r_[-1, rec[:-1]] != rec))
    episode = np.cumsum(start) - 1
    episode[fog == 0] = -1
    return episode


def build_raw_windows(force=False):
    """Raw windows (n, 120, 24) float32 plus per-window metadata.

    Metadata columns (aligned with the feature table rows):
    ``recording, subjectID, t_start, severity`` (majority grade among the FoG
    samples, 0 if none), ``severity_share`` (share of that grade among FoG
    samples), ``episode_id`` (episode holding most FoG samples, -1 if none) and
    ``episode_severity`` (majority grade of that whole episode).
    """
    if _RAW_CACHE.exists() and _META_CACHE.exists() and not force:
        X = np.load(_RAW_CACHE)["X"]
        meta = pd.read_csv(_META_CACHE)
    else:
        fog_star = load_sensor_data()
        episode = _episodes(fog_star)
        grade = fog_star["fog_severity"].to_numpy().astype(int)
        ep_grade = (pd.Series(grade[episode >= 0]).groupby(episode[episode >= 0])
                    .agg(lambda g: np.bincount(g).argmax()))
        positions, rows_meta = [], []
        for rec_id, rec in fog_star.groupby("recording"):
            rows = rec.index.to_numpy()
            times = rec["timestamp"].to_numpy()
            for s in range(0, len(rows) - WIN + 1, STEP):
                idx = rows[s:s + WIN]
                positions.append(idx)
                g = grade[idx][grade[idx] > 0]
                e = episode[idx][episode[idx] >= 0]
                sev = np.bincount(g).argmax() if len(g) else 0
                ep = np.bincount(e).argmax() if len(e) else -1
                rows_meta.append({
                    "recording": rec_id, "subjectID": rec["subjectID"].iloc[0],
                    "t_start": times[s], "severity": sev,
                    "severity_share": (g == sev).mean() if len(g) else np.nan,
                    "episode_id": ep,
                    "episode_severity": int(ep_grade[ep]) if ep >= 0 else 0,
                })
        X = fog_star[SIGNAL_COLUMNS].to_numpy(dtype=np.float32)[np.asarray(positions)]
        meta = pd.DataFrame(rows_meta)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(_RAW_CACHE, X=X)
        meta.to_csv(_META_CACHE, index=False)
    table, _ = load_table()
    assert len(meta) == len(table) == len(X)
    np.testing.assert_array_equal(meta["recording"], table["recording"])
    np.testing.assert_array_equal(meta["subjectID"], table["subjectID"])
    np.testing.assert_allclose(meta["t_start"], table["t_start"])
    return X, meta


def full_table():
    """Feature table joined with severity/episode metadata, plus raw windows."""
    table, features = load_table()
    X, meta = build_raw_windows()
    extra = meta[["severity", "severity_share", "episode_id", "episode_severity"]].copy()
    extra["severity_name"] = extra["severity"].map(SEVERITY_NAMES)
    table = pd.concat([table, extra], axis=1)
    return table, features, X


def outer_folds(groups, n_splits=5):
    """Participant folds identical to notebook 05 (``GroupKFold(5)``), saved to disk."""
    groups = np.asarray(groups)
    splits = list(GroupKFold(n_splits=n_splits).split(groups, groups, groups))
    assignment = {}
    for fold, (_, test) in enumerate(splits, start=1):
        for g in np.unique(groups[test]):
            assignment[g] = fold
    pd.Series(assignment, name="fold").rename_axis("subjectID").to_csv(_FOLDS)
    for train, test in splits:
        assert not set(groups[train]) & set(groups[test])
    return splits


def detection_dataset():
    """Windows used for detection (fog_share > 0.5 -> 1, == 0 -> 0), as in notebook 05.

    Returns ``data`` (feature table rows plus ``y``), ``features``, raw windows
    ``X_raw`` aligned with ``data`` and the five shared participant folds.
    """
    table, features, X = full_table()
    keep = ((table["fog_share"] > 0.5) | (table["fog_share"] == 0)).to_numpy()
    data = table[keep].reset_index(drop=True).copy()
    data["y"] = (data["fog_share"] > 0.5).astype(int)
    splits = outer_folds(data["subjectID"].to_numpy())
    return data, features, X[keep], splits


def to_sensor_dict(X, sensors=SENSORS):
    """(n, T, 24) array -> raw[sensor][kind] of shape (n, T, 3) for ``extract_features``."""
    out = {}
    for s in sensors:
        out[s] = {}
        for k in KINDS:
            cols = [SIGNAL_COLUMNS.index(f"{s}_{k}_{a}") for a in AXES]
            out[s][k] = X[:, :, cols]
    return out


def channel_index(sensors):
    return [i for i, c in enumerate(SIGNAL_COLUMNS) if c.split("_")[0] in sensors]
