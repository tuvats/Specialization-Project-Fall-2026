"""
Load the time-aligned DABI recordings (Louie et al. 2026, Nature Medicine; GPi DBS for gait) after
they have been exported from MATLAB with code/matlab/export_dabi.m.

Per recording (data/DABI-Louie2026/export/<recording>/), all on one time axis t_s (seconds from start):
  lfp_left / lfp_right   500 Hz; key0, key1 = GPi depth lead (contacts +2-0, +3-1),
                                 key2, key3 = motor-cortex paddle (contacts +9-8, +11-10)
  accel_left / right     implant accelerometer
  delsys_<rate>Hz        EMG (1111/1259 Hz: tibialis anterior, soleus, hands), IMU acc/gyro (148 Hz),
                         magnetometers (74 Hz), goniometers (296 Hz), foot FSRs (519 Hz)
  xsens                  full-body kinematics (~60 Hz)
  gait_events            heel strikes / toe offs; stored for the whole session, so load() keeps only
                         the events inside the recording
  adaptive_left / right  (Figure3A only) adaptive DBS state, stimulation amplitude (mA), detector outputs

Some recordings overlap in time (e.g. P2_file3 lies within P2_file4): recordings() flags them.

Usage:
    .venv\\Scripts\\python code\\dabi\\load_dabi.py      # overview of the exported recordings
"""

from pathlib import Path

import pandas as pd

EXPORT_DIR = Path(__file__).resolve().parents[2] / "data" / "DABI-Louie2026" / "export"
LFP_CHANNELS = {"key0": "GPi +2-0", "key1": "GPi +3-1", "key2": "cortex +9-8", "key3": "cortex +11-10"}
SESSION_GAP_MIN = 30


def recordings() -> pd.DataFrame:
    """One row per recording, with session number and overlap with other recordings of the same session."""
    r = pd.read_csv(EXPORT_DIR / "recordings.csv")
    r["start_utc"] = pd.to_datetime(r["start_utc"], format="mixed", utc=True)
    r["end_utc"] = r["start_utc"] + pd.to_timedelta(r["duration_s"], unit="s")
    r = r.sort_values(["patient", "start_utc"]).reset_index(drop=True)
    new_session = r.groupby("patient")["start_utc"].diff() > pd.Timedelta(minutes=SESSION_GAP_MIN)
    r["session"] = new_session.groupby(r["patient"]).cumsum() + 1
    r["overlaps"] = [
        ", ".join(o.recording for o in r.itertuples()
                  if o.recording != row.recording and o.patient == row.patient
                  and o.start_utc < row.end_utc and row.start_utc < o.end_utc)
        for row in r.itertuples()
    ]
    return r


def load(recording: str) -> dict[str, pd.DataFrame | dict[int, pd.DataFrame]]:
    folder = EXPORT_DIR / recording
    data: dict = {}
    for name in ["lfp_left", "lfp_right", "accel_left", "accel_right", "xsens",
                 "adaptive_left", "adaptive_right", "device_settings_left", "device_settings_right"]:
        path = folder / f"{name}.csv"
        if path.exists():
            data[name] = pd.read_csv(path, low_memory=False)
    data["delsys"] = {int(p.stem.split("_")[1][:-2]): pd.read_csv(p) for p in sorted(folder.glob("delsys_*Hz.csv"))}

    duration = data["lfp_left"]["t_s"].iloc[-1]
    events = pd.read_csv(folder / "gait_events.csv").melt(var_name="event", value_name="t_s").dropna()
    events = events[(events.t_s >= 0) & (events.t_s <= duration)]
    events["side"] = events["event"].str[0].map({"L": "left", "R": "right"})
    events["type"] = events["event"].str[1:].map({"HS": "heel strike", "TO": "toe off"})
    data["gait_events"] = events.sort_values("t_s").reset_index(drop=True)
    return data


def delsys_channels(data: dict, kind: str) -> dict[str, pd.Series]:
    """All Delsys channels of one kind ('EMG', 'ACC', 'GYRO', 'Goni', 'FSR'), as {name: series with t_s index}."""
    out = {}
    for df in data["delsys"].values():
        for col in df.columns[1:]:
            if f"_{kind}" in col or f"_{kind.upper()}" in col:
                out[col] = pd.Series(df[col].to_numpy(), index=df["t_s"].to_numpy(), name=col)
    return out


def main() -> None:
    r = recordings()
    print(r[["recording", "patient", "session", "start_utc", "duration_s", "has_adaptive", "overlaps"]].to_string(index=False))
    d = load(r.recording.iloc[0])
    print(f"\n{r.recording.iloc[0]}: LFP {d['lfp_left'].shape}, Delsys rates {list(d['delsys'])}, "
          f"Xsens {d['xsens'].shape}, gait events in recording: {len(d['gait_events'])}")
    print("EMG channels:", list(delsys_channels(d, "EMG")))


if __name__ == "__main__":
    main()
