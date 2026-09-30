"""
Load per-gait-cycle kinematic features from the FIG6_Therapy/GAIT dataset for
PD patients (P1-P4) and healthy controls (Healthy1-6) into one tidy DataFrame.

Each row is one gait cycle: 165 kinematic features (step timing, joint
angles, trunk/head stability, etc. - see cycles_labels_vfinal.txt) plus
metadata (group, participant, side, session, cycle index) and, for
patients, the DBS/medication condition recorded for that session.

Source: data/ActivityDependentDBS_DATA_CODE/1_DATA_and_SCRIPTS/FIG6_Therapy/GAIT/_Data
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "ActivityDependentDBS_DATA_CODE"
    / "1_DATA_and_SCRIPTS"
    / "FIG6_Therapy"
    / "GAIT"
    / "_Data"
)

PATIENT_IDS = ["P1", "P2", "P3", "P4"]
HEALTHY_IDS = [f"Healthy{i}" for i in range(1, 7)]

# Cycle-delimiting event: 'strike' matches the authors' own analysis (visualization_PCA.py, phase='strike').
PHASE = "strike"

# P4 was processed with an older/different pipeline version and never computed these 7 features
# (its cycles_labels_vfinal.txt has 158 entries instead of 165). Dropped dataset-wide so every
# participant - including P4, which is 76% of the PD cycles - has a consistent feature set.
DROPPED_FEATURES = [
    "fft_ang_ank_elv", "fft_ang_kne_elv", "fft_ang_hip_elv", "fft_ang_leg_elv",
    "fft_ang_arm_elv", "fft_ang_ank_ang", "fft_ang_kne_ang",
]

# P4's motion-capture recording used a different calibration/reference frame than every
# other participant: for these features, P4's own mean sits 500-2500 standard deviations
# from the other 9 participants' means (found via explore_feature_distributions.py's
# participant_scale_outlier_zscores). Not a real biomechanical value - set to NaN for P4
# rather than dropped for everyone, since the other 9 participants' values are fine.
P4_BROKEN_CALIBRATION_FEATURES = [
    "step_relative_len", "head_lat_amp_rot", "trunk_lat_amp_rot", "heel_height",
    "Len_head_travel_rot", "step_height", "Len_trunk_travel_rot", "foot_traj",
    "step_len", "head_vert_amp_rot", "step_lateral_amp", "trunk_vert_amp_rot",
    "hip_height", "lag_ccor_tib_fem_hip_elv", "step_time",
]


def _feature_names(params_dir: Path) -> list[str]:
    return params_dir.joinpath("cycles_labels_vfinal.txt").read_text().split()


def _load_cycles_file(path: Path, feature_names: list[str]) -> pd.DataFrame:
    matrix = np.loadtxt(path)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    return pd.DataFrame(matrix, columns=feature_names)


def _load_side(params_dir: Path, side: str, participant_id: str, feature_names: list[str]) -> pd.DataFrame:
    prefix = f"{side}_gait_params_{PHASE}_"
    frames = []
    for path in sorted(params_dir.glob(f"{prefix}*_vf2_{participant_id}.txt")):
        session = int(path.stem[len(prefix):].split("_vf2_")[0])
        df = _load_cycles_file(path, feature_names)
        df.insert(0, "cycle_index", np.arange(len(df)))
        df.insert(0, "session", session)
        df.insert(0, "side", side)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_participant(participant_dir: Path, participant_id: str, group: str) -> pd.DataFrame:
    params_dir = participant_dir / "PARAMS"
    feature_names = _feature_names(params_dir)
    df = pd.concat(
        [_load_side(params_dir, side, participant_id, feature_names) for side in ("left", "right")],
        ignore_index=True,
    )
    df.insert(0, "participant", participant_id)
    df.insert(0, "group", group)
    return df


def _attach_patient_labels(df: pd.DataFrame, participant_dir: Path, participant_id: str) -> pd.DataFrame:
    labels_path = participant_dir / f"labels_patient{participant_id}_final.xlsx"
    if not labels_path.exists():
        return df
    labels = pd.read_excel(labels_path)
    labels.columns = [c.replace(" ", "") for c in labels.columns]  # P2's file has "rec _id" with a stray space
    labels = labels.rename(columns={"rec_id": "session"})
    labels["medication"] = labels["medication"].str.lower()  # P2's file has "OFF" where others have "off"
    return df.merge(labels, on="session", how="left")


def load_all_gait_cycles(data_root: Path = DATA_ROOT) -> pd.DataFrame:
    """One row per gait cycle across every PD patient and healthy control."""
    frames = []

    for pid in PATIENT_IDS:
        participant_dir = data_root / pid
        df = _load_participant(participant_dir, pid, group="PD")
        df = _attach_patient_labels(df, participant_dir, pid)
        frames.append(df)

    for hid in HEALTHY_IDS:
        participant_dir = data_root / "Healthy" / hid
        frames.append(_load_participant(participant_dir, hid, group="Healthy"))

    df = pd.concat(frames, ignore_index=True)
    df = df.drop(columns=DROPPED_FEATURES)
    df.loc[df["participant"] == "P4", P4_BROKEN_CALIBRATION_FEATURES] = np.nan
    return df


if __name__ == "__main__":
    df = load_all_gait_cycles()
    print("shape:", df.shape)
    print("\ncycles per participant:\n", df.groupby(["group", "participant"]).size())

    pd_df = df[df.group == "PD"]
    print("\nunmatched-label PD sessions (should be empty):\n", pd_df.loc[pd_df["programm_DBS"].isna(), ["participant", "session"]].drop_duplicates())
    print("\nPD cycles by condition:\n", pd_df.groupby(["participant", "programm_DBS", "medication"]).size())
