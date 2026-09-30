"""
Re-implement the authors' LFP locomotor-state decoder (pycnbi trainer, run via
2_CODE/DECODER/src/python/config_trainer_gait.py) in modern Python and check
that it reproduces their published cross-validation results for P4, the only
participant whose raw LFP (.fif) is included in the dataset.

Pipeline, matching pycnbi/decoder/features.py + trainer.py:
  X: 1.5 s epochs after each REST/WALK trigger -> sliding 1 s windows with a
     1-sample (4 ms) step = 126 windows per epoch -> MNE multitaper PSD
     (low_bias, non-adaptive, normalization='length'), one feature per 1 Hz
     bin in [fmin, fmax] per channel, no log/scaling.
  y: the trigger label of the epoch, repeated for each of its 126 windows.
  Model: RandomForest(1000 trees, max_depth=5, sqrt features,
     class_weight='balanced_subsample', random_state=666).
  CV: StratifiedShuffleSplit over EPOCHS (8 folds, 20% test, seed 0); all
     windows of an epoch stay on the same side. Reported accuracy / macro F1
     are means over folds; the confusion matrix is summed over folds then
     row-normalized.

Reference values: DECODER/Data/P4/{OFF,ON}/fif/classifier_{L,R}/cv_result.txt
"""

from __future__ import annotations  # lets the type hints below also run in the authors' Python 3.8 env

import re
import sys
from pathlib import Path

import mne
import numpy as np
from mne.time_frequency import psd_array_multitaper
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit

DECODER_DATA = (
    Path(__file__).resolve().parents[2]
    / "data" / "ActivityDependentDBS_DATA_CODE" / "2_CODE" / "DECODER" / "Data" / "P4"
)

# Trigger codes from src/Triggerdef/triggerdef_Rest_Walk.ini (7 = STAND, unused in the 2-class decoder).
CLASSES = {1: "REST", 3: "WALK"}

EPOCH = (0.0, 1.5)
WLEN_SEC = 1.0
WSTEP_SAMPLES = 1

# (therapy, channel) -> PSD range used for the published classifier (read from its cv_result.txt).
CONFIGS = {
    ("OFF", "LEFT"): (7, 70),
    ("OFF", "RIGHT"): (15, 70),
    ("ON", "LEFT"): (7, 70),
    ("ON", "RIGHT"): (15, 70),
}


def load_epochs(therapy: str, channels: str | list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Epochs from all P4 recordings of one therapy condition.

    Returns data [epochs x channels x times], labels [epochs], file index [epochs] (position of the
    epoch's recording in the sorted file list - needed for leave-one-file-out), and sfreq.
    """
    picks = [channels] if isinstance(channels, str) else list(channels)
    fif_files = sorted((DECODER_DATA / therapy / "fif").glob("*.fif"))
    data, labels, file_idx = [], [], []
    for i, fif in enumerate(fif_files):
        raw = mne.io.read_raw_fif(fif, preload=True, verbose="ERROR")
        events = mne.find_events(raw, stim_channel="TRIGGER", shortest_event=1, verbose="ERROR")
        epochs = mne.Epochs(
            raw, events, {name: code for code, name in CLASSES.items()},
            tmin=EPOCH[0], tmax=EPOCH[1], picks=picks, baseline=None,
            detrend=None, proj=False, preload=True, on_missing="warning", verbose="ERROR",
        )
        data.append(epochs.get_data())
        labels.append(epochs.events[:, -1])
        file_idx.append(np.full(len(epochs), i))
    return np.concatenate(data), np.concatenate(labels), np.concatenate(file_idx), raw.info["sfreq"]


def sliding_psd(epochs_data: np.ndarray, sfreq: float, fmin: float, fmax: float) -> np.ndarray:
    """[epochs x channels x times] -> [epochs x windows x (channels*freqs)]"""
    w_frames = int(round(sfreq * WLEN_SEC))
    w_starts = np.arange(0, epochs_data.shape[2] - w_frames, WSTEP_SAMPLES)
    windows = np.stack([epochs_data[:, :, s:s + w_frames] for s in w_starts], axis=1)
    n_ep, n_win, n_ch, _ = windows.shape
    psd, _ = psd_array_multitaper(
        windows.reshape(n_ep * n_win, n_ch, w_frames), sfreq, fmin=fmin, fmax=fmax,
        bandwidth=None, adaptive=False, low_bias=True, normalization="length", verbose="ERROR",
    )
    return psd.reshape(n_ep, n_win, -1)


def cross_validate(X: np.ndarray, epoch_labels: np.ndarray) -> dict:
    cv = StratifiedShuffleSplit(n_splits=8, test_size=0.2, random_state=0)
    label_set = sorted(CLASSES)
    accs, f1s, cm_sum = [], [], 0
    for train, test in cv.split(X, epoch_labels):
        clf = RandomForestClassifier(
            n_estimators=1000, max_features="sqrt", max_depth=5,
            class_weight="balanced_subsample", random_state=666, n_jobs=-1,
        )
        n_win = X.shape[1]
        clf.fit(np.concatenate(X[train]), np.repeat(epoch_labels[train], n_win))
        y_test = np.repeat(epoch_labels[test], n_win)
        y_pred = clf.predict(np.concatenate(X[test]))
        accs.append(accuracy_score(y_test, y_pred))
        f1s.append(f1_score(y_test, y_pred, average="macro"))
        cm_sum = cm_sum + confusion_matrix(y_test, y_pred, labels=label_set)
    return dict(acc=np.mean(accs), f1=np.mean(f1s), cm=cm_sum / cm_sum.sum(axis=1, keepdims=True))


def published_result(therapy: str, channel: str) -> dict:
    text = (DECODER_DATA / therapy / "fif" / f"classifier_{channel[0]}" / "cv_result.txt").read_text()
    return dict(
        acc=float(re.search(r"Average accuracy: ([\d.]+)", text).group(1)),
        f1=float(re.search(r"Average F1 score: ([\d.]+)", text).group(1)),
    )


def main() -> None:
    for (therapy, channel), (fmin, fmax) in CONFIGS.items():
        data, labels, _, sfreq = load_epochs(therapy, channel)
        X = sliding_psd(data, sfreq, fmin, fmax)
        ours = cross_validate(X, labels)
        theirs = published_result(therapy, channel)
        counts = {CLASSES[c]: int((labels == c).sum()) for c in CLASSES}
        print(f"\nP4 {therapy} {channel} {fmin}-{fmax} Hz | X {X.shape} | epochs {counts}")
        print(f"  accuracy  ours {ours['acc']:.2f}   published {theirs['acc']:.2f}")
        print(f"  macro F1  ours {ours['f1']:.2f}   published {theirs['f1']:.2f}")
        print("  confusion (rows=true REST/WALK):\n" + np.array2string(ours["cm"], precision=2, prefix="  "))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
