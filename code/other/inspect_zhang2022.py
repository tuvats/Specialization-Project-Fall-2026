"""
Inspect the filtered multimodal FoG dataset of Zhang/Li et al. (Sci Data 2022; Mendeley
10.17632/r8gmbtv7w2.3): per task file - duration, sampling rate, FoG label share and episodes,
which IMUs are present, missing/constant channels, and signal ranges per modality.

Expects the unzipped download in data/Zhang2022-filtered/ ("Filtered Data/<patient>/[OFF_n/]task_n.txt").
Usage:
    .venv\\Scripts\\python code\\other\\inspect_zhang2022.py            # writes results/zhang2022/task_summary.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT / "data" / "Zhang2022-filtered" / "Filtered Data"
OUT_DIR = PROJECT / "results" / "zhang2022"
FS = 500.0

# Column layout per README (1-based there); the files also start with a row-index column.
EEG = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "P7", "P8", "Fz", "Cz", "Pz",
       "FC1", "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6"]  # README lists "C4, C4": the first is presumably C3
EXG = [f"exg{i}" for i in range(1, 6)]  # EMG/ECG/EOG - order differs per patient (README table "Order of 27-31 columns")
IMU_SITES = ["LShank", "RShank", "Waist", "Arm"]
IMU = [f"{s}_{c}" for s in IMU_SITES for c in ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "nc_or_sc")]
COLUMNS = ["index", "clock"] + EEG + EXG + IMU + ["fog"]


def task_files(data_dir: Path = DATA_DIR) -> list[Path]:
    return sorted(data_dir.rglob("task_*.txt"))


def load_task(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS, dtype={"clock": str}, low_memory=False)
    num = df.columns.drop("clock")
    df[num] = df[num].astype(np.float32)
    return df


def fog_episodes(fog: np.ndarray) -> np.ndarray:
    """Durations (s) of runs of consecutive FoG samples."""
    edges = np.diff(np.concatenate([[0], fog.astype(np.int8), [0]]))
    return (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) / FS


def summarize(path: Path) -> dict:
    df = load_task(path)
    rel = path.relative_to(DATA_DIR)
    clock = pd.to_timedelta(df["clock"].str.pad(8, fillchar="0")).dt.total_seconds().to_numpy()
    dt = np.diff(clock)
    fog = df["fog"].to_numpy() == 1
    episodes = fog_episodes(fog)
    present = [s for s in IMU_SITES if (df[[f"{s}_acc_x", f"{s}_acc_y", f"{s}_acc_z"]].abs().sum().sum() > 0)]
    numeric = df.drop(columns=["index", "clock"])
    return {
        "patient": rel.parts[0],
        "session": rel.parts[1] if len(rel.parts) == 3 else "",
        "task": path.stem,
        "rows": len(df),
        "minutes": round(len(df) / FS / 60, 2),
        "fs_from_clock": round(1 / np.median(dt), 1) if len(dt) else np.nan,
        "clock_gaps_over_10ms": int((dt > 0.01).sum()),
        "fog_pct": round(100 * fog.mean(), 1),
        "fog_episodes": len(episodes),
        "fog_ep_median_s": round(float(np.median(episodes)), 1) if len(episodes) else np.nan,
        "imus_present": "+".join(present),
        "nan_values": int(numeric.isna().sum().sum()),
        "constant_channels": int((numeric.std() == 0).sum()),
        "labels_not_0_1": int((~df["fog"].isin([0, 1])).sum()),
        "eeg_absmax": float(df[EEG].abs().max().max()),
        "exg_absmax": float(df[EXG].abs().max().max()),
        "acc_absmax": float(df[[c for c in IMU if "_acc_" in c]].abs().max().max()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in task_files():
        rows.append(summarize(path))
        print(f"{path.relative_to(DATA_DIR)}: {rows[-1]['minutes']} min, FoG {rows[-1]['fog_pct']}%", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "task_summary.csv", index=False)

    print(f"\n{len(summary)} task files, {summary.patient.nunique()} patients, {summary.minutes.sum():.1f} min total")
    fog_min = (summary.minutes * summary.fog_pct / 100).sum()
    print(f"FoG: {fog_min:.1f} min ({100 * fog_min / summary.minutes.sum():.1f}%), {summary.fog_episodes.sum()} episodes")
    print("\nper patient:")
    per_patient = summary.groupby("patient").agg(
        tasks=("task", "size"), minutes=("minutes", "sum"), fog_episodes=("fog_episodes", "sum"),
        imus=("imus_present", lambda s: " | ".join(sorted(set(s)))),
    )
    per_patient["fog_pct"] = (summary.assign(f=summary.minutes * summary.fog_pct).groupby("patient").f.sum() / per_patient.minutes).round(1)
    print(per_patient.round(1).to_string())
    print("\nquality checks over all files:")
    print(summary[["fs_from_clock", "clock_gaps_over_10ms", "nan_values", "constant_channels", "labels_not_0_1"]].describe().loc[["min", "max"]].to_string())
    print("\nabsolute max per modality (units as stored):")
    print(summary[["eeg_absmax", "exg_absmax", "acc_absmax"]].describe().loc[["50%", "max"]].to_string())


if __name__ == "__main__":
    main()
