"""S13b: Borzi-style evaluation (train on 11 participants, test on 6) on 20 splits that match
the description in Borzi et al. (2025): 4/1/1 non-freezers, matched age/H&Y/UPDRS-III/FoG-Q,
about 185 s FoG in validation and 327 s in test. The exact split is not published.
"""
import itertools
import os
import pickle
import sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cnn_experiments import COMMON, config
from data import DATA_DIR, RESULTS_DIR, detection_dataset
from detection import CNNDetector, fog_probability, make_svm
from run_s13 import VARIANTS

OUT = RESULTS_DIR / "s13_splits"
OUT.mkdir(parents=True, exist_ok=True)


def candidate_splits(n=20, seed=0):
    cl = pd.read_csv(DATA_DIR / "clinical_data.csv").set_index("subjectID")
    s = pd.read_csv(DATA_DIR / "sensor_data.csv", usecols=["subjectID", "fog"])
    cl["fog_s"] = (s.groupby("subjectID").fog.sum() / 60).reindex(cl.index).fillna(0)
    cl["h_y"] = cl["h_y"].fillna(cl["h_y"].mean())
    ids = np.array(cl.index)
    V = cl[["age", "h_y", "updrs_iii", "fog_q"]].to_numpy(float)
    F = cl["fog_s"].to_numpy()
    non, fr = np.flatnonzero(F == 0), np.flatnonzero(F > 0)
    tv, tt = np.array([68.2, 2.5, 40.8, 20.8]), np.array([70.5, 2.7, 38.7, 20.7])
    sub = lambda nn, ff, k: (np.array((a,) + b) for a in nn for b in itertools.combinations(ff, k))
    res = []
    for v in sub(non, fr, 4):
        if abs(F[v].sum() - 185) > 25 or np.abs(V[v].mean(0) - tv).sum() > 5:
            continue
        for t in sub(np.setdiff1d(non, v), np.setdiff1d(fr, v), 5):
            if abs(F[t].sum() - 327) <= 30 and np.abs(V[t].mean(0) - tt).sum() <= 5:
                res.append((tuple(sorted(ids[v])), tuple(sorted(ids[t]))))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(res), size=n, replace=False)
    return [res[i] for i in pick], len(res)


if __name__ == "__main__":
    splits, n_total = candidate_splits()
    pd.DataFrame([{"split": i, "validation": v, "test": t} for i, (v, t) in enumerate(splits)]).to_csv(OUT / "splits.csv", index=False)
    print(n_total, "matching splits; using 20", flush=True)
    data, features, X_raw, _ = detection_dataset()
    y, groups = data["y"].to_numpy(), data["subjectID"].to_numpy()
    models = {"our CNN": {**COMMON, **config("B1_A2_window_ensemble_mag")},
              "Borzi setup": {**COMMON, **VARIANTS["S13_V3_borzi_gyroL_mean"]}}
    for i, (val, test) in enumerate(splits):
        train = np.flatnonzero(~np.isin(groups, val + test))
        te = np.flatnonzero(np.isin(groups, test))
        path = OUT / f"split{i}.pkl"
        if path.exists():
            continue
        r = {"validation": val, "test": test}
        for name, cfg in models.items():
            m = CNNDetector(**{**cfg, "random_state": 0}).fit(X_raw[train], y[train], groups=groups[train])
            p = fog_probability(m, X_raw[te])
            r[name] = (roc_auc_score(y[te], p), average_precision_score(y[te], p))
        svm = make_svm().fit(data.iloc[train][features], y[train])
        p = fog_probability(svm, data.iloc[te][features])
        r["SVM"] = (roc_auc_score(y[te], p), average_precision_score(y[te], p))
        path.write_bytes(pickle.dumps(r))
        print(i, {k: round(v[0], 3) for k, v in r.items() if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], float)}, flush=True)
