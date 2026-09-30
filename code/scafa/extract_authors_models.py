"""
Extract the structure and input/output dimensions of the authors' trained decoders, and the
outputs of the trained P4 decoders on P4's own recordings, into plain files that the project
.venv (and notebooks/scafa/01_dataset_overview.ipynb) can read.

The classifier-64bit.pkl files were pickled with scikit-learn 0.23.2 and only load in the
authors' NeuroPDdecoder env, so run this with:

    code\\scafa\\with_neuropd_env.bat code\\scafa\\extract_authors_models.py

Outputs (results/authors_models/):
  model_summary.json
      One entry per trained model (FIG3 PD1-PD17+PD21 OFF/ON, P3, P4 OFF/ON x L/R): classifier type
      and hyperparameters, classes, input channels, PSD range, window, number of input features,
      top-10 features, published CV accuracy / F1.
  p4_{OFF,ON}_{L,R}_predictions.csv
      The trained P4 model applied to every 1 s window of every P4 epoch, with features computed by
      the model's own saved PSD estimator: true label, predicted label, class probabilities.
      These models were trained on all of P4's epochs, so this is in-sample output - it shows the
      model's input/output behaviour, not how well it generalises.
"""

from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replicate_lfp_decoder import CLASSES, DECODER_DATA, load_epochs  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
DATASET = PROJECT / "data" / "ActivityDependentDBS_DATA_CODE"
FIG3_DATA = DATASET / "1_DATA_and_SCRIPTS" / "FIG3_Decoder" / "DATA"
DECODER_ROOT = DATASET / "2_CODE" / "DECODER" / "Data"
OUT_DIR = PROJECT / "results" / "authors_models"

# All class codes used across the trigger definitions in 2_CODE/DECODER/src/Triggerdef/.
CLASS_NAMES = {1: "REST", 2: "MED", 3: "WALK", 7: "STAND"}


def model_dirs() -> list[tuple[str, str, Path]]:
    """(participant, condition, classifier folder) for every published trained model."""
    dirs = []
    pd_ids = sorted((p.name for p in FIG3_DATA.iterdir() if p.is_dir()), key=lambda s: int(s[2:]))
    for pid in pd_ids:
        for cond in ("OFF", "ON"):
            d = FIG3_DATA / pid / f"classifier_{cond}"
            if (d / "classifier-64bit.pkl").exists():
                dirs.append((pid, cond, d))
    dirs.append(("P3", "OFF+ON (medication)", DECODER_ROOT / "P3" / "fif" / "classifier"))
    for therapy in ("OFF", "ON"):
        for side in ("L", "R"):
            dirs.append(("P4", f"{therapy} {side}", DECODER_ROOT / "P4" / therapy / "fif" / f"classifier_{side}"))
    return dirs


def load_bundle(model_dir: Path) -> dict:
    with open(model_dir / "classifier-64bit.pkl", "rb") as f:
        return pickle.load(f)


def feature_labels(bundle: dict) -> list[tuple[str, float]]:
    """(channel, frequency in Hz) for each input feature, in the model's feature order
    (channel block x frequency block, see pycnbi/decoder/features.py)."""
    channels = [bundle["ch_names"][p] for p in bundle["picks"]]
    n_per_channel = bundle["cls"].n_features_ // len(channels)
    freq_step = bundle["sfreq"] / bundle["w_frames"]
    freqs = bundle["psde"].fmin + freq_step * np.arange(n_per_channel)
    return [(ch, round(float(f), 3)) for ch in channels for f in freqs]


def published_cv(model_dir: Path) -> dict:
    cv_file = model_dir / "cv_result.txt"
    if not cv_file.exists():
        return {"accuracy": None, "f1": None}
    text = cv_file.read_text()
    acc = re.search(r"Average accuracy: ([\d.]+)", text)
    f1 = re.search(r"Average F1 score: ([\d.]+)", text)
    return {"accuracy": float(acc.group(1)) if acc else None, "f1": float(f1.group(1)) if f1 else None}


def summarize(participant: str, condition: str, model_dir: Path) -> dict:
    bundle = load_bundle(model_dir)
    clf, psde = bundle["cls"], bundle["psde"]
    labels = feature_labels(bundle)
    top = np.argsort(clf.feature_importances_)[::-1][:10]
    return {
        "participant": participant,
        "condition": condition,
        "path": model_dir.relative_to(DATASET).as_posix(),
        "classifier": type(clf).__name__,
        "n_estimators": clf.n_estimators,
        "max_depth": clf.max_depth,
        "max_features": clf.max_features,
        "class_weight": clf.class_weight,
        "classes": [CLASS_NAMES.get(int(c), str(c)) for c in clf.classes_],
        "n_classes": len(clf.classes_),
        "channels": [bundle["ch_names"][p] for p in bundle["picks"]],
        "sfreq": bundle["sfreq"],
        "psd_fmin": psde.fmin,
        "psd_fmax": psde.fmax,
        "epoch_s": list(bundle["epochs"]),
        "window_s": bundle["w_frames"] / bundle["sfreq"],
        "window_step_samples": bundle["wstep"],
        "n_features": clf.n_features_,
        "top10_features": [
            {"channel": labels[i][0], "freq_hz": labels[i][1], "importance_pct": round(100 * float(clf.feature_importances_[i]), 2)}
            for i in top
        ],
        "published_cv": published_cv(model_dir),
    }


def p4_predictions(therapy: str, side: str) -> pd.DataFrame:
    bundle = load_bundle(DECODER_ROOT / "P4" / therapy / "fif" / f"classifier_{side}")
    clf, psde = bundle["cls"], bundle["psde"]
    channels = [bundle["ch_names"][p] for p in bundle["picks"]]
    w_frames, wstep = bundle["w_frames"], bundle["wstep"]

    data, labels, file_idx, _ = load_epochs(therapy, channels)
    w_starts = np.arange(0, data.shape[2] - w_frames, wstep)
    windows = np.stack([data[:, :, s:s + w_frames] for s in w_starts], axis=1)
    n_ep, n_win, n_ch, _ = windows.shape
    # The model's own saved PSD estimator -> exactly the features it was trained on.
    X = psde.transform(windows.reshape(n_ep * n_win, n_ch, w_frames)).reshape(n_ep * n_win, -1)
    assert X.shape[1] == clf.n_features_, (X.shape, clf.n_features_)

    clf.n_jobs = -1
    proba = clf.predict_proba(X)
    fif_names = [f.name for f in sorted((DECODER_DATA / therapy / "fif").glob("*.fif"))]
    epoch = np.repeat(np.arange(n_ep), n_win)
    df = pd.DataFrame({
        "epoch": epoch,
        "file": [fif_names[i] for i in file_idx[epoch]],
        "window": np.tile(np.arange(n_win), n_ep),
        "window_start_s": np.tile(w_starts / bundle["sfreq"], n_ep),
        "true_label": [CLASSES[c] for c in np.repeat(labels, n_win)],
        "pred_label": [CLASS_NAMES[int(c)] for c in clf.classes_[proba.argmax(axis=1)]],
    })
    for j, c in enumerate(clf.classes_):
        df[f"p_{CLASS_NAMES[int(c)]}"] = proba[:, j]
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = [summarize(*d) for d in model_dirs()]
    (OUT_DIR / "model_summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"Saved {len(summaries)} model summaries to {OUT_DIR / 'model_summary.json'}")

    for therapy in ("OFF", "ON"):
        for side in ("L", "R"):
            df = p4_predictions(therapy, side)
            out = OUT_DIR / f"p4_{therapy}_{side}_predictions.csv"
            df.to_csv(out, index=False)
            acc = (df["true_label"] == df["pred_label"]).mean()
            print(f"P4 {therapy} {side}: {df['epoch'].nunique()} epochs x {df['window'].nunique()} windows, "
                  f"in-sample window accuracy {acc:.2f} -> {out.name}")


if __name__ == "__main__":
    main()
