import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def find_onsets(samples: pd.DataFrame) -> pd.DataFrame:
    """
    Return rows where the binary FoG label changes from 0 to 1.
    The onsets are found by computing the difference between consecutive samples of the FoG label in each recording.
    """
    change = samples.groupby("recording")["fog"].diff()
    onsets = samples[change == 1][["recording", "subjectID", "taskID", "timestamp"]]

    return onsets

def plot_onset(samples, row, before=10, after=3,
               signals=("ankleL_gyro_z", "ankleR_gyro_z", "back_gyro_x", "back_gyro_y", "back_gyro_z")):
    """Plot several signals from `before` seconds before to `after` seconds after an FoG onset."""
    # All samples from the recording this onset belongs to
    rec = samples[samples.recording == row.recording]
    task_names = {1: "TUG", 2: "Stand 1 min", 3: "Walk back/forth", 4: "Walk + doorway",
              5: "Walk + water", 6: "Walk + counting", 7: "360° turn"}

    # Time relative to the onset: negative = before freezing, 0 = onset, positive = during/after
    t = rec.timestamp - row.timestamp

    # True for the samples inside the time window we want to show
    win = (t >= -before) & (t <= after)

    # One subplot per signal, stacked vertically; sharex=True gives them the same time axis
    fig, axes = plt.subplots(len(signals), 1, figsize=(14, 2 * len(signals)), sharex=True)
    for ax, signal in zip(axes, signals):
        ax.plot(t[win], rec[signal][win], lw=0.7)

        # Shade the samples labelled as FoG in red
        ax.fill_between(t[win], rec[signal][win].min(), rec[signal][win].max(),
                        where=rec.fog[win] == 1, color="red", alpha=0.2)

        # Dashed vertical line at the onset
        ax.axvline(0, color="k", ls="--", lw=0.8)
        ax.set_ylabel(signal, fontsize=8)

    axes[-1].set_xlabel("time relative to FoG onset (s)")
    axes[0].set_title(f"subject {row.subjectID}, task {row.taskID} ({task_names[row.taskID]}), "
                      f"FoG type: {row.fog_type}")
    plt.show()

def clean_time_before_onset(samples, i):
    """Seconds without FoG before the onset in row i: back to the end of the previous
    episode, or to the start of the recording if there was no earlier episode."""
    rec = samples[samples.recording == samples.at[i, "recording"]]
    before = rec.loc[:i - 1]                      # samples before the onset (same recording)
    fog_before = before[before.fog == 1]
    start = fog_before.timestamp.max() if len(fog_before) else rec.timestamp.iloc[0]
    return samples.at[i, "timestamp"] - start

def onset_average(samples, values, before=10, after=3):
    """Align `values` (one value per sample) at every FoG onset.
    Returns the time axis and a table with one row per onset and one column per time point."""
    offsets = np.arange(-before * 60, after * 60 + 1)       # samples relative to the onset (60 Hz)
    rec_ids = samples["recording"].values
    segments = []
    onsets = find_onsets(samples)
    for i in onsets.index:
        idx = i + offsets
        ok = (idx >= 0) & (idx < len(samples))              # stay inside the data
        ok[ok] = rec_ids[idx[ok]] == rec_ids[i]              # only samples from the same recording
        seg = np.full(len(offsets), np.nan)                   # start with "missing"
        seg[ok] = values[idx[ok]]
        segments.append(seg)
    return offsets / 60, np.array(segments)

def time_to_next_onset(window_end, onset_times):
    """Return seconds to the first onset strictly after the window ends."""
    onset_times = np.asarray(onset_times)
    later = onset_times[onset_times > window_end]
    return later.min() - window_end if later.size else np.nan