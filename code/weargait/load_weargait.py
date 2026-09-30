"""
Find and load WearGait-PD data (Synapse syn52540892; 100 PD + 85 controls, 13 IMUs + insoles +
walkway at 100 Hz) from data/WearGait-PD/, whatever the local folder layout - files are located by
name, so new downloads can be dropped in anywhere below that folder (code/weargait/organize_weargait.py
sorts them into a Synapse-like layout).

File naming on Synapse:
  <ID>_<Task>.csv   one task of one participant (the .mat files hold the same data per participant,
                    all tasks inside, as MATLAB timetables - not read here)
  Tasks: SelfPace, HurriedPace, SelfPace_mat, HurriedPace_mat (the part across the PKMAS walkway),
         SelfPace_matTURN, TandemGait, TUG, Balance, SelfPace_doorpat (mock door frame), FreeWalk
  Group (PD / control) comes from the clinical tables: ID prefixes (HC, NLS, WHC, WPD) are not
  reliable, and some control files carry a " (control)" suffix.

Usage:
    .venv\\Scripts\\python code\\weargait\\load_weargait.py      # summary of what is available locally
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "WearGait-PD"
FS = 100.0

CLINICAL_FILES = {
    "PD": "PD - Demographic+Clinical - datasetV1.csv",
    "control": "CONTROLS - Demographic+Clinical - datasetV1.csv",
}
WALKWAY_METRICS_FILE = "PKMAS Walkway Gait Metrics - HP+SP.csv"
LABEL_COLUMNS = ["GeneralEvent", "ClinicalEvent", "Location"]
# Raw walkway pressure map per sample, stored as "|"-separated lists of the active sensor cells
# (x, y, pressure level, foot L/R/Other) - kept as text; only filled in the *_mat tasks.
WALKWAY_COLUMNS = ["Walkway_X", "Walkway_Y", "WalkwayPressureLevel", "WalkwayFoot"]

# <ID>[ (control)][_<Task>].<ext>, e.g. "NLS207 (control)_HurriedPace_mat.csv", "NLS124.mat",
# "NLS005s1_TUG.csv" (Version 2 longitudinal sessions carry an s<n> suffix)
FILE_PATTERN = re.compile(r"^(?P<id>[A-Za-z]+\d+(?:s\d+)?)(?P<control> \(control\))?(?:_(?P<task>[A-Za-z_]+))?\.(?P<ext>csv|mat)$")


def parse_filename(name: str) -> dict | None:
    """{'participant', 'task' (None for a whole-participant .mat), 'ext', 'marked_control'} or None."""
    m = FILE_PATTERN.match(name)
    if not m:
        return None
    return {"participant": m["id"], "task": m["task"], "ext": m["ext"], "marked_control": bool(m["control"])}


def find_file(name: str, data_dir: Path = DATA_DIR) -> Path:
    matches = list(data_dir.rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name} not found below {data_dir}")
    return matches[0]


def load_clinical(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Both clinical tables (the real header is on the 2nd line), with 'participant' and 'group'."""
    tables = []
    for group, name in CLINICAL_FILES.items():
        df = pd.read_csv(find_file(name, data_dir), header=1, encoding="utf-8-sig", low_memory=False)
        df = df.dropna(how="all")
        df.insert(0, "group", group)
        df.insert(0, "participant", df["Subject ID"].astype(str).str.strip())
        tables.append(df)
    return pd.concat(tables, ignore_index=True)


def participant_groups(data_dir: Path = DATA_DIR) -> dict[str, str]:
    clinical = load_clinical(data_dir)
    return dict(zip(clinical["participant"], clinical["group"]))


def list_recordings(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per task CSV found below data_dir: participant, group, task, path, MB."""
    groups = participant_groups(data_dir)
    rows = []
    for path in data_dir.rglob("*.csv"):
        info = parse_filename(path.name)
        if info is None or info["task"] is None:
            continue
        base_id = re.sub(r"s\d+$", "", info["participant"])
        rows.append({
            "participant": info["participant"],
            "group": groups.get(base_id, "control" if info["marked_control"] else "unknown"),
            "task": info["task"],
            "path": path,
            "MB": round(path.stat().st_size / 1e6, 1),
        })
    return pd.DataFrame(rows, columns=["participant", "group", "task", "path", "MB"]).sort_values(["participant", "task"], ignore_index=True)


def load_task(participant: str, task: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One task recording at 100 Hz: Time (s), label columns as categories, walkway columns as text,
    other sensor columns as float32."""
    recordings = list_recordings(data_dir)
    match = recordings[(recordings.participant == participant) & (recordings.task == task)]
    if match.empty:
        raise FileNotFoundError(f"no CSV for {participant} / {task} below {data_dir}")
    df = pd.read_csv(match.iloc[0]["path"], low_memory=False)
    # MATLAB exported the timetable's duration row times as text, e.g. "0.01 sec"
    df["Time"] = pd.to_numeric(df["Time"].astype(str).str.replace(" sec", "", regex=False), errors="coerce")
    for col in df.columns:
        if col in LABEL_COLUMNS:
            df[col] = df[col].fillna("unlabeled").astype("category")
        elif col not in WALKWAY_COLUMNS and col != "Time":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
    return df


def load_walkway_metrics(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """PKMAS walkway gait metrics, one row per participant x task, columns '<metric> | <statistic>'.

    The raw file has a 2-line header: metric name (repeated for each of its statistics) and
    statistic (#Samples, Mean, Mean - Ratio, Mean - ASI, S.D., %CV).
    """
    path = find_file(WALKWAY_METRICS_FILE, data_dir)
    header = pd.read_csv(path, header=None, nrows=2, encoding="utf-8-sig", dtype=str).fillna("")
    columns = [f"{m.strip()} | {s.strip()}" if s.strip() else m.strip() for m, s in zip(header.iloc[0], header.iloc[1])]
    df = pd.read_csv(path, header=None, skiprows=2, names=columns, encoding="utf-8-sig", low_memory=False)
    df = df.dropna(how="all").rename(columns={"Participant ID": "participant", "PD vs Control": "group", "Task": "task"})
    for col in ("task", "participant", "group"):
        df[col] = df[col].astype(str).str.strip()
    metric_cols = df.columns.drop(["task", "participant", "group"])
    df[metric_cols] = df[metric_cols].apply(pd.to_numeric, errors="coerce")
    return df.reset_index(drop=True)


def main() -> None:
    clinical = load_clinical()
    print(f"clinical tables: {clinical.group.value_counts().to_dict()} participants, {clinical.shape[1]} columns")

    recordings = list_recordings()
    print(f"\ntask CSVs found: {len(recordings)} ({recordings.MB.sum():.0f} MB), "
          f"participants: {recordings.groupby('group').participant.nunique().to_dict()}")
    print(pd.crosstab(recordings.task, recordings.group).to_string())
    mats = [p for p in DATA_DIR.rglob("*.mat") if (i := parse_filename(p.name)) and i["task"] is None]
    print(f"whole-participant .mat files (MATLAB only): {len(mats)}")

    example = recordings.iloc[0]
    df = load_task(example.participant, example.task)
    fs = 1 / np.median(np.diff(df["Time"].to_numpy()))
    print(f"\nexample {example.participant} / {example.task}: {df.shape[0]} samples x {df.shape[1]} columns, ~{fs:.0f} Hz")
    print(f"  GeneralEvent: {df['GeneralEvent'].value_counts().to_dict()}")

    metrics = load_walkway_metrics()
    print(f"\nPKMAS walkway metrics: {metrics.shape[0]} rows x {metrics.shape[1] - 3} metric columns")
    print(pd.crosstab(metrics.task, metrics.group).to_string())


if __name__ == "__main__":
    main()
