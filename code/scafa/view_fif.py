"""
Make a decoder .fif recording human-readable: print a summary (channels,
sampling rate, duration, activity events), optionally export the signal and
events to CSV, and optionally open MNE's interactive signal browser.

Usage (from the project root):
    .venv\\Scripts\\python code\\scafa\\view_fif.py <file.fif>            # summary only
    .venv\\Scripts\\python code\\scafa\\view_fif.py <file.fif> --csv      # + CSV export to results/fif_csv/
    .venv\\Scripts\\python code\\scafa\\view_fif.py <file.fif> --plot     # + interactive plot
"""

import argparse
from pathlib import Path

import mne
import pandas as pd

CSV_DIR = Path(__file__).resolve().parents[2] / "results" / "fif_csv"

# Union of the trigger definitions in 2_CODE/DECODER/src/Triggerdef/ used for P3/P4.
EVENT_NAMES = {1: "REST", 2: "STIM/MED", 3: "WALK", 7: "STAND"}


def load(path: Path) -> tuple[mne.io.Raw, pd.DataFrame]:
    raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
    events = mne.find_events(raw, stim_channel="TRIGGER", shortest_event=1, verbose="ERROR")
    events_df = pd.DataFrame({
        "time_s": events[:, 0] / raw.info["sfreq"] - raw.first_time,
        "code": events[:, 2],
        "label": [EVENT_NAMES.get(c, "?") for c in events[:, 2]],
    })
    return raw, events_df


def signal_frame(raw: mne.io.Raw) -> pd.DataFrame:
    # Values exactly as stored in the file (the decoder's input). Not raw.to_data_frame(): with a
    # stim channel present it applies its V->uV scaling to the wrong LFP channel.
    lfp = [c for c in raw.ch_names if c != "TRIGGER"]
    return pd.DataFrame(raw.get_data(picks=lfp).T, columns=lfp).assign(time_s=raw.times)[["time_s", *lfp]]


def print_summary(raw: mne.io.Raw, events_df: pd.DataFrame) -> None:
    lfp = [c for c in raw.ch_names if c != "TRIGGER"]
    print(f"Channels: {raw.ch_names}  (LFP: {lfp})")
    print(f"Sampling rate: {raw.info['sfreq']:.0f} Hz | duration: {raw.times[-1]:.1f} s | {raw.n_times} samples")
    print(f"\nEvents per label:\n{events_df['label'].value_counts().to_string()}")
    print(f"\nFirst 10 events:\n{events_df.head(10).to_string(index=False)}")
    print(f"\nFirst 5 samples (as stored):\n{signal_frame(raw).head().to_string(index=False)}")


def export_csv(path: Path, raw: mne.io.Raw, events_df: pd.DataFrame) -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    signal_csv = CSV_DIR / f"{path.stem}_signal.csv"
    events_csv = CSV_DIR / f"{path.stem}_events.csv"
    signal_frame(raw).to_csv(signal_csv, index=False)
    events_df.to_csv(events_csv, index=False)
    print(f"\nSaved {signal_csv}\nSaved {events_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fif", type=Path)
    parser.add_argument("--csv", action="store_true", help="export signal and events to CSV")
    parser.add_argument("--plot", action="store_true", help="open the interactive signal browser")
    args = parser.parse_args()

    raw, events_df = load(args.fif)
    print_summary(raw, events_df)
    if args.csv:
        export_csv(args.fif, raw, events_df)
    if args.plot:
        events = events_df.assign(sample=(events_df["time_s"] * raw.info["sfreq"]).round().astype(int))
        raw.plot(
            events=events[["sample"]].assign(z=0, code=events_df["code"]).to_numpy(),
            event_id={v: k for k, v in EVENT_NAMES.items() if k in set(events_df["code"])},
            duration=20, scalings="auto", title=str(args.fif.name), block=True,
        )


if __name__ == "__main__":
    main()
