"""Inspect FIF recordings without modifying them (requires mne and numpy)."""

import argparse
from pathlib import Path

import mne
import numpy as np


DEFAULT_DATA = (
    Path(__file__).resolve().parents[1]
    / "data/ActivityDependentDBS_DATA_CODE/2_CODE/DECODER/Data"
)


def inspect_file(path, plot=False):
    """Print metadata and trigger counts; optionally open MNE's signal browser."""
    print("\n" + "=" * 72)
    print(path)
    with mne.io.read_raw_fif(str(path), preload=False, verbose="ERROR") as raw:
        sfreq = raw.info["sfreq"]
        print("Sampling rate: {} Hz".format(sfreq))
        print("Samples: {:,}".format(raw.n_times))
        print("Duration: {:.2f} s ({:.2f} min)".format(
            raw.n_times / sfreq, raw.n_times / sfreq / 60
        ))
        print("First sample index: {}".format(raw.first_samp))
        print("Recorded filter metadata: high-pass={} Hz, low-pass={} Hz".format(
            raw.info["highpass"], raw.info["lowpass"]
        ))
        print("  Filter metadata does not establish the full preprocessing history.")
        print("Channels (MNE types are file metadata, not verified sensor identities):")
        for name, kind in zip(raw.ch_names, raw.get_channel_types()):
            print("  {:20s} {}{}".format(
                name, kind, " [marked bad]" if name in raw.info["bads"] else ""
            ))

        print("Annotations: {}".format(len(raw.annotations)))
        if len(raw.annotations):
            labels, counts = np.unique(raw.annotations.description, return_counts=True)
            for label, count in zip(labels, counts):
                print("  {}: {}".format(label, count))

        triggers = [name for name in raw.ch_names if "TRIGGER" in name.upper()]
        for name in triggers:
            # Read only this channel. Count in chunks to avoid loading all signals.
            counts = {}
            transitions = 0
            previous = None
            for start in range(0, raw.n_times, 250000):
                values = raw.get_data(
                    picks=[name], start=start, stop=min(start + 250000, raw.n_times)
                )[0]
                if previous is not None:
                    transitions += int(values[0] != previous)
                transitions += int(np.count_nonzero(values[1:] != values[:-1]))
                previous = values[-1]
                unique, frequencies = np.unique(values, return_counts=True)
                for value, count in zip(unique, frequencies):
                    key = str(float(value))
                    counts[key] = counts.get(key, 0) + int(count)
            print("Trigger channel {}: {} value transitions".format(name, transitions))
            print("  Value -> sample count (not event count):")
            for value, count in list(counts.items())[:30]:
                print("  {} -> {:,}".format(value, count))
            if len(counts) > 30:
                print("  ... {} more distinct values".format(len(counts) - 30))
            print("  Activity meanings require the experiment's trigger mapping.")
        if not triggers:
            print("No channel with TRIGGER in its name.")

        if plot:
            raw.plot(duration=10, n_channels=len(raw.ch_names), block=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", type=Path, default=DEFAULT_DATA,
        help="FIF file or directory to search recursively (default: decoder Data folder)",
    )
    parser.add_argument(
        "--plot", action="store_true", help="Open signal browser for a single FIF file"
    )
    args = parser.parse_args()
    path = args.path.resolve()
    if not path.exists():
        parser.error("Path does not exist: {}".format(path))
    files = sorted(path.rglob("*.fif")) if path.is_dir() else [path]
    if not files:
        parser.error("No FIF files found in {}".format(path))
    if args.plot and len(files) != 1:
        parser.error("Use --plot with one FIF file, rather than a directory of files.")
    print("Found {} file(s). Files are opened read-only.".format(len(files)))
    failures = 0
    for file in files:
        try:
            inspect_file(file, plot=args.plot)
        except Exception as exc:
            failures += 1
            print("ERROR inspecting {}: {}".format(file, exc))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
