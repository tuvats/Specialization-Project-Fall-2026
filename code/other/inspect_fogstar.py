"""
Inspect the FoG-STAR dataset (Borzi et al., Sci Data 2026; Zenodo 10.5281/zenodo.17838806):
structure, signal quality, sampling/timing, label distributions and how much data there is per
participant / task / activity - the same questions we asked of the activity-dependent DBS dataset.

Expects the Zenodo files in data/FoG-STAR/ (see README). Usage:
    .venv\\Scripts\\python code\\other\\inspect_fogstar.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "FoG-STAR"
FS = 60.0

ACTIVITIES = {1: "Walk", 2: "Sit", 3: "Stand", 4: "Sit-to-stand", 5: "Stand-to-sit", 6: "Turn-right", 7: "Turn-left"}
SEVERITY = {0: "none", 1: "Shuffling", 2: "Trembling", 3: "Akinesia"}
TASKS = {1: "Timed Up-and-Go", 2: "Stand 1min", 3: "Walk back/forth", 4: "Walk+Doorway",
         5: "Walk+Water", 6: "Walk+Count", 7: "360 turn"}
RECORDING = ["subjectID", "sessionID", "taskID"]


def load_fogstar(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    sensors = pd.read_csv(data_dir / "sensor_data.csv")
    clinical = pd.read_csv(data_dir / "clinical_data.csv")
    return sensors, clinical


def signal_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.endswith(("_x", "_y", "_z"))]


def minutes(n_samples: int) -> float:
    return round(n_samples / FS / 60, 1)


def check_structure(df: pd.DataFrame) -> None:
    sig = signal_columns(df)
    print(f"sensor_data.csv: {len(df):,} rows x {df.shape[1]} columns = {minutes(len(df))} min at {FS:.0f} Hz")
    print(f"signal columns ({len(sig)}): {sorted({c.split('_')[0] for c in sig})} x {{acc, gyro}} x {{x, y, z}}")
    print(f"participants: {df.subjectID.nunique()} | recordings (subject/session/task): {df.groupby(RECORDING).ngroups}")
    missing = df.isna().sum()
    print(f"missing values: {missing[missing > 0].to_dict() or 'none'}")
    print("value ranges (acc in g, gyro in deg/s):")
    for kind in ("acc", "gyro"):
        cols = [c for c in sig if f"_{kind}_" in c]
        v = df[cols].to_numpy()
        print(f"  {kind:4s}: min {np.nanmin(v):9.2f}  1% {np.nanpercentile(v, 1):8.2f}  99% {np.nanpercentile(v, 99):8.2f}  max {np.nanmax(v):9.2f}")


def check_timing(df: pd.DataFrame) -> None:
    # README says 'timestamp (ms)', but the values step by 1/60: they are seconds from the start of each recording.
    dt = df.groupby(RECORDING)["timestamp"].diff().dropna()
    print(f"\ntimestamp step: median {dt.median():.5f} s (1/60 = {1 / FS:.5f}) | "
          f"min {dt.min():.5f} | max {dt.max():.5f} | steps != 1/60 (+-1%): {(abs(dt - 1 / FS) > 0.01 / FS).sum()}")
    # Time runs on through a subject's session (tasks are cut from one continuous recording), so only the
    # first task of each session starts at 0.
    starts = df.groupby(RECORDING)["timestamp"].first()
    print(f"tasks starting at t=0: {int((starts == 0).sum())} of {len(starts)} (time continues across tasks within a session)")
    dur = df.groupby(RECORDING).size() / FS
    print(f"recording duration (s): median {dur.median():.1f}, min {dur.min():.1f}, max {dur.max():.1f}")


def check_labels(df: pd.DataFrame) -> None:
    print("\nactivity labels (minutes):")
    act = df.activity.map(ACTIVITIES).fillna(df.activity.astype(str)).value_counts()
    print(pd.DataFrame({"min": act.map(minutes), "%": (100 * act / len(df)).round(1)}).to_string())

    fog = df.fog == 1
    print(f"\nFoG: {minutes(fog.sum())} min = {100 * fog.mean():.1f}% of samples; "
          f"participants with FoG: {df.loc[fog, 'subjectID'].nunique()}/{df.subjectID.nunique()}")
    # an episode = a run of consecutive FoG samples within one recording
    run_start = fog & ~fog.groupby([df[c] for c in RECORDING]).shift(fill_value=False)
    episodes = run_start.sum()
    ep_id = run_start.cumsum().where(fog)
    ep_len = df[fog].groupby(ep_id[fog]).size() / FS
    print(f"FoG episodes: {episodes} | duration (s): median {ep_len.median():.1f}, min {ep_len.min():.2f}, max {ep_len.max():.1f}")
    sev = df.loc[fog, "fog_severity"].map(SEVERITY).value_counts()
    print(f"FoG severity during FoG (minutes): {sev.map(minutes).to_dict()}")
    print(f"severity labelled outside FoG: {int(((df.fog == 0) & (df.fog_severity > 0)).sum())} samples")

    print("\nactivity x FoG (minutes):")
    print(pd.crosstab(df.activity.map(ACTIVITIES), df.fog.map({0: "no FoG", 1: "FoG"})).map(minutes).to_string())


def check_participants(df: pd.DataFrame, clinical: pd.DataFrame) -> None:
    per_subj = df.groupby("subjectID").agg(
        minutes=("timestamp", lambda s: minutes(len(s))),
        tasks=("taskID", "nunique"),
        sessions=("sessionID", "nunique"),
        fog_min=("fog", lambda s: minutes(s.sum())),
    )
    per_subj["fog_%"] = (100 * per_subj.fog_min / per_subj.minutes).round(1)
    table = per_subj.join(clinical.set_index("subjectID")[["h_y", "updrs_iii", "fog_q"]])
    print("\nper participant (with clinical scores):")
    print(table.to_string())
    print(f"\nclinical missing values: {clinical.isna().sum()[clinical.isna().sum() > 0].to_dict()}")
    print("\nminutes per task:")
    print(df.taskID.map(TASKS).value_counts().map(minutes).to_string())


def main() -> None:
    df, clinical = load_fogstar()
    check_structure(df)
    check_timing(df)
    check_labels(df)
    check_participants(df, clinical)


if __name__ == "__main__":
    main()
