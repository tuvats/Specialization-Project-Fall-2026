"""
Activity-specific features from the raw WearGait-PD recordings (100 Hz), one row per
participant x task x activity - the input for an activity-dependent healthy-like score.

Segments come from the per-sample activity label (GeneralEvent). Signals used (present in every
recording, whatever the IMU setup):
  - L/R Foot Contact (insoles, 0/1): gait events. Heel strike = 0 -> 1, giving stride time,
    stance %, double support %, cadence, their variability (%CV) and left/right asymmetry.
  - LowerBack_FreeAcc_E/N/U: trunk acceleration without gravity in the earth frame (U = vertical),
    so it doesn't depend on how the sensor sits: RMS, jerk, step/stride regularity (autocorrelation).
  - LowerBack_Gyr_X/Y/Z: trunk angular velocity (turning, sway, sit-to-stand).
  - L/R_Wrist_Gyr_X/Y/Z: arm swing (if the wrist sensors exist in the recording).

Activities and where they come from:
  Walk        SelfPace, HurriedPace, SelfPace_mat, HurriedPace_mat (label "Walk")
  Turn        SelfPace, HurriedPace, SelfPace_matTURN, TUG (label "Turn")
  SitToStand  TUG (label "SitToStand")
  TurnToSit   TUG (label "TurnToSit")

Each segment gives one feature vector; the output keeps the median over a participant's segments
(per task and activity), with the number of segments and total duration.

Usage (from the project root; ~1 file per participant x task is read, only the needed columns):
    .venv\\Scripts\\python code\\weargait\\imu_features.py            # -> results/weargait_imu_features.csv
    .venv\\Scripts\\python code\\weargait\\imu_features.py --limit 5  # quick test on 5 participants
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_weargait import list_recordings  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
OUT_PATH = PROJECT / "results" / "weargait_imu_features.csv"
FS = 100.0

ACTIVITY_TASKS = {
    "Walk": ["SelfPace", "HurriedPace", "SelfPace_mat", "HurriedPace_mat"],
    "Turn": ["SelfPace", "HurriedPace", "SelfPace_matTURN", "TUG"],
    "SitToStand": ["TUG"],
    "TurnToSit": ["TUG"],
}
TASKS = sorted({t for tasks in ACTIVITY_TASKS.values() for t in tasks})
MIN_SEGMENT_S = {"Walk": 3.0, "Turn": 1.0, "SitToStand": 0.5, "TurnToSit": 1.0}

TRUNK_ACC = ["LowerBack_FreeAcc_E", "LowerBack_FreeAcc_N", "LowerBack_FreeAcc_U"]
TRUNK_GYR = ["LowerBack_Gyr_X", "LowerBack_Gyr_Y", "LowerBack_Gyr_Z"]
WRIST_GYR = {side: [f"{side}_Wrist_Gyr_{a}" for a in "XYZ"] for side in ("L", "R")}
CONTACT = ["L Foot Contact", "R Foot Contact"]
COLUMNS = ["GeneralEvent", *CONTACT, *TRUNK_ACC, *TRUNK_GYR, *WRIST_GYR["L"], *WRIST_GYR["R"]]


def load_signals(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    df = pd.read_csv(path, usecols=[c for c in COLUMNS if c in header], low_memory=False)
    for col in df.columns.drop("GeneralEvent"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["GeneralEvent"] = df["GeneralEvent"].fillna("unlabeled").astype(str)
    return df


def segments(labels: pd.Series, activity: str) -> list[tuple[int, int]]:
    """(start, stop) sample indices of consecutive runs of one activity label."""
    is_act = (labels == activity).to_numpy()
    edges = np.diff(np.concatenate([[0], is_act.astype(np.int8), [0]]))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    min_len = int(MIN_SEGMENT_S[activity] * FS)
    return [(a, b) for a, b in zip(starts, stops) if b - a >= min_len]


def cv(x: np.ndarray) -> float:
    return float(100 * np.std(x) / np.mean(x)) if len(x) > 2 and np.mean(x) > 0 else np.nan


def asymmetry(left: float, right: float) -> float:
    """Symmetry index in %: 0 = symmetric."""
    return float(100 * abs(left - right) / (0.5 * (left + right))) if left + right > 0 else np.nan


def gait_events(seg: pd.DataFrame) -> dict:
    """Stride/stance/double-support features from the insole foot contacts."""
    out = {}
    contact = {s: (seg[f"{s} Foot Contact"].to_numpy() > 0.5).astype(np.int8) for s in ("L", "R")}
    strides, stances, strikes = {}, {}, {}
    for side, c in contact.items():
        d = np.diff(c)
        hs, to = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1  # heel strike, toe off
        strikes[side] = hs
        stride = np.diff(hs) / FS
        stride = stride[(stride > 0.6) & (stride < 2.5)]  # plausible gait cycles only
        stance = []
        for a, b in zip(hs[:-1], hs[1:]):
            off = to[(to > a) & (to < b)]
            if len(off) and 0.6 < (b - a) / FS < 2.5:
                stance.append(100 * (off[0] - a) / (b - a))
        strides[side], stances[side] = stride, np.array(stance)
    all_strides = np.concatenate(list(strides.values()))
    out["n_steps"] = sum(len(v) for v in strikes.values())
    out["stride_time_s"] = float(np.median(all_strides)) if len(all_strides) else np.nan
    # two steps per stride; counting steps over the segment instead would be biased low by the partial
    # steps at its start and end
    out["cadence_steps_min"] = 120 / out["stride_time_s"] if len(all_strides) else np.nan
    out["stride_time_cv"] = cv(all_strides)
    out["stance_pct"] = float(np.nanmedian(np.concatenate(list(stances.values())))) if any(len(v) for v in stances.values()) else np.nan
    out["double_support_pct"] = float(100 * np.mean((contact["L"] == 1) & (contact["R"] == 1)))
    if len(strides["L"]) and len(strides["R"]):
        out["stride_time_asym"] = asymmetry(np.median(strides["L"]), np.median(strides["R"]))
    if len(stances["L"]) and len(stances["R"]):
        out["stance_asym"] = asymmetry(np.median(stances["L"]), np.median(stances["R"]))
    out["n_strides"] = len(all_strides)
    return out


def autocorr_regularity(x: np.ndarray, step_s: float) -> tuple[float, float]:
    """Step and stride regularity: autocorrelation at the step and stride lag (Moe-Nilssen & Helbostad)."""
    x = x - np.mean(x)
    if len(x) < 3 * FS or not np.isfinite(step_s) or np.std(x) == 0:
        return np.nan, np.nan
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac = ac / (ac[0] * (len(x) - np.arange(len(x))) / len(x))  # unbiased, normalized
    def peak_near(lag_s: float) -> float:
        lag = int(round(lag_s * FS))
        lo, hi = max(1, int(lag * 0.7)), min(len(ac) - 1, int(lag * 1.3))
        return float(np.max(ac[lo:hi])) if hi > lo else np.nan
    return peak_near(step_s), peak_near(2 * step_s)


def trunk_features(seg: pd.DataFrame, step_s: float = np.nan) -> dict:
    out = {}
    if not set(TRUNK_ACC) <= set(seg.columns) or seg[TRUNK_ACC].isna().all().any():
        return out
    acc = seg[TRUNK_ACC].interpolate(limit_direction="both").to_numpy()
    vert, horiz = acc[:, 2], np.hypot(acc[:, 0], acc[:, 1])
    out["trunk_acc_vert_rms"] = float(np.std(vert))
    out["trunk_acc_horiz_rms"] = float(np.std(horiz))
    jerk = np.diff(acc, axis=0) * FS
    out["trunk_jerk_rms"] = float(np.sqrt(np.mean(np.sum(jerk ** 2, axis=1))))
    out["trunk_acc_peak"] = float(np.max(np.linalg.norm(acc, axis=1)))
    if np.isfinite(step_s):
        out["step_regularity_vert"], out["stride_regularity_vert"] = autocorr_regularity(vert, step_s)
    if set(TRUNK_GYR) <= set(seg.columns):
        gyr = np.linalg.norm(seg[TRUNK_GYR].interpolate(limit_direction="both").to_numpy(), axis=1)
        out["trunk_gyr_rms"] = float(np.sqrt(np.mean(gyr ** 2)))
        out["trunk_gyr_peak"] = float(np.max(gyr))
    return out


def arm_features(seg: pd.DataFrame) -> dict:
    out, rms = {}, {}
    for side, cols in WRIST_GYR.items():
        if set(cols) <= set(seg.columns) and not seg[cols].isna().all().any():
            g = np.linalg.norm(seg[cols].interpolate(limit_direction="both").to_numpy(), axis=1)
            rms[side] = float(np.sqrt(np.mean(g ** 2)))
    if rms:
        out["arm_swing_gyr_rms"] = float(np.mean(list(rms.values())))
    if len(rms) == 2:
        out["arm_swing_asym"] = asymmetry(rms["L"], rms["R"])
    return out


def segment_features(seg: pd.DataFrame, activity: str) -> dict:
    out = {"duration_s": len(seg) / FS}
    if activity == "Walk":
        gait = gait_events(seg)
        out.update(gait)
        out.update(trunk_features(seg, gait.get("stride_time_s", np.nan) / 2))
        out.update(arm_features(seg))
    elif activity == "Turn":
        # turns last ~1-3 s: too short for whole strides, so count steps instead
        gait = gait_events(seg)
        out["steps_in_turn"] = gait["n_steps"]
        out["turn_step_rate_min"] = 60 * gait["n_steps"] / out["duration_s"]
        out["double_support_pct"] = gait["double_support_pct"]
        out.update(trunk_features(seg))
    else:  # SitToStand, TurnToSit: transition quality
        out.update(trunk_features(seg))
    return out


def sensor_inventory() -> pd.DataFrame:
    """One row per recording: which IMU sites it has and whether the signals used here exist
    (reads only the CSV headers)."""
    rows = []
    for _, rec in list_recordings().iterrows():
        with open(rec["path"], encoding="utf-8-sig") as f:
            cols = f.readline().strip().split(",")
        imus = sorted({c[:-6] for c in cols if c.endswith("_Acc_X")})
        rows.append({"participant": rec["participant"], "group": rec["group"], "task": rec["task"],
                     "n_imu": len(imus), "imus": "+".join(imus),
                     **{f"has_{name}": all(c in cols for c in needed) for name, needed in
                        [("foot_contact", CONTACT), ("trunk_acc", TRUNK_ACC), ("trunk_gyr", TRUNK_GYR),
                         ("wrists", WRIST_GYR["L"] + WRIST_GYR["R"])]}})
    return pd.DataFrame(rows)


def recording_features(path: Path, participant: str, group: str, task: str) -> tuple[list[dict], dict]:
    """Feature rows (one per activity found) and seconds per activity label for one recording."""
    try:
        df = load_signals(path)
    except Exception as err:  # corrupt / unexpected file: report and skip
        return [{"participant": participant, "group": group, "task": task, "error": str(err)}], {}
    labels = {"participant": participant, "group": group, "task": task,
              **(df["GeneralEvent"].value_counts() / FS).to_dict()}
    rows = []
    for activity, tasks in ACTIVITY_TASKS.items():
        if task not in tasks:
            continue
        feats = [segment_features(df.iloc[a:b], activity) for a, b in segments(df["GeneralEvent"], activity)]
        if not feats:
            continue
        seg_df = pd.DataFrame(feats)
        row = {"participant": participant, "group": group, "task": task, "activity": activity,
               "n_segments": len(seg_df), "total_duration_s": seg_df["duration_s"].sum()}
        row.update(seg_df.drop(columns="duration_s").median(numeric_only=True).to_dict())
        row["segment_duration_s"] = seg_df["duration_s"].median()
        rows.append(row)
    return rows, labels


def extract_all(limit: int | None = None, workers: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features (participant x task x activity) and label durations (participant x task)."""
    rec = list_recordings()
    rec = rec[rec["task"].isin(TASKS)]
    if limit:
        keep = rec.drop_duplicates("participant").groupby("group").head(limit)["participant"]
        rec = rec[rec["participant"].isin(keep)]
    jobs = list(zip(rec["path"], rec["participant"], rec["group"], rec["task"]))
    rows, label_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (feats, labels) in enumerate(pool.map(recording_features, *zip(*jobs), chunksize=4), 1):
            rows += feats
            if labels:
                label_rows.append(labels)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)} recordings", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(label_rows).fillna(0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only this many participants per group (quick test)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    suffix = "_test" if args.limit else ""
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    inventory = sensor_inventory()
    inventory.to_csv(OUT_PATH.with_name(f"weargait_sensor_inventory{suffix}.csv"), index=False)
    print(f"sensor inventory: {len(inventory)} recordings, IMUs per recording {inventory.n_imu.value_counts().sort_index().to_dict()}")

    features, labels = extract_all(args.limit, args.workers)
    features.to_csv(OUT_PATH.with_name(OUT_PATH.stem + f"{suffix}.csv"), index=False)
    labels.to_csv(OUT_PATH.with_name(f"weargait_label_durations{suffix}.csv"), index=False)
    errors = features["error"].notna().sum() if "error" in features else 0
    print(f"\n{len(features)} feature rows ({features.participant.nunique()} participants), {errors} unreadable files")
    print(features.groupby(["activity", "group"]).participant.nunique().unstack().to_string())


if __name__ == "__main__":
    main()
