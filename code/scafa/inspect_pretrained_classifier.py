"""
Load one of the authors' pre-trained classifier-64bit.pkl files and print what's
actually inside it (classes, feature count, hyperparameters, feature importances).

These were pickled with scikit-learn 0.23.2 - modern scikit-learn (this project's
.venv) cannot unpickle them (the internal decision-tree node format changed).
This script must be run with the old NeuroPDdecoder conda environment's own
python.exe, not the project's .venv:

    <path-to>\\NeuroPDdecoder\\python.exe code\\scafa\\inspect_pretrained_classifier.py [path-to-classifier-64bit.pkl]

Default target: FIG3_Decoder/DATA/PD1/classifier_OFF/classifier-64bit.pkl
"""

import pickle
import sys
from pathlib import Path

DEFAULT_CLASSIFIER = (
    Path(__file__).resolve().parents[2]
    / "data" / "ActivityDependentDBS_DATA_CODE" / "1_DATA_and_SCRIPTS"
    / "FIG3_Decoder" / "DATA" / "PD1" / "classifier_OFF" / "classifier-64bit.pkl"
)


def inspect(path: Path) -> None:
    with open(path, "rb") as f:
        bundle = pickle.load(f)

    print(f"Loaded: {path}")
    print(f"Bundle keys: {list(bundle.keys())}\n")

    print(f"classes: {bundle.get('classes')}")
    print(f"channels: {bundle.get('ch_names')}")
    print(f"sfreq: {bundle.get('sfreq')}")
    print(f"window: w_seconds={bundle.get('w_seconds')} w_frames={bundle.get('w_frames')} wstep={bundle.get('wstep')}")
    print(f"psde (PSD estimator): {bundle.get('psde')}\n")

    clf = bundle["cls"]
    print(f"Classifier type: {type(clf)}")
    print(f"n_estimators: {getattr(clf, 'n_estimators', '?')}")
    print(f"max_depth: {getattr(clf, 'max_depth', '?')}")
    print(f"class_weight: {getattr(clf, 'class_weight', '?')}")
    print(f"classes_: {getattr(clf, 'classes_', '?')}")

    # Attribute was renamed between old and new sklearn (n_features_ -> n_features_in_).
    n_features = getattr(clf, "n_features_in_", None) or getattr(clf, "n_features_", "?")
    print(f"n_features: {n_features}")

    importances = getattr(clf, "feature_importances_", None)
    if importances is not None:
        print(f"feature_importances_ shape: {importances.shape}")
        print(f"top 5 feature indices by importance: {importances.argsort()[::-1][:5]}")

    epochs = bundle.get("epochs")
    print(f"\nepochs: type={type(epochs)} value={epochs}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CLASSIFIER
    inspect(target)
