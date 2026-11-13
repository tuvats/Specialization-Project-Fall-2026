"""Nested hyperparameter tuning for activity classification (notebook S7).

Outer loop: the shared five participant folds. Inner loop: GroupKFold(4) over
the training participants. For every outer fold, each configuration is scored
by inner macro-F1; the best one is refitted on all training participants and
applied to the test participants, which never influence the choice.

Class-specific decision weights: the inner out-of-fold probabilities of the
chosen configuration are used to learn one multiplicative weight per class
(coordinate search maximizing macro-F1 of argmax(p * w)); the weights are then
applied to the outer test probabilities.

Results are cached per (model, feature set, outer fold) in results/fogstar/tuning.
"""

import itertools
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import severity as S
from data import RESULTS_DIR

OUT = RESULTS_DIR / "tuning"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = np.array(S.ACTIVITIES)

RF_GRID = [dict(max_features=mf, min_samples_leaf=leaf, class_weight=cw)
           for mf, leaf, cw in itertools.product(["sqrt", 0.2], [1, 3, 8], ["balanced", "balanced_subsample"])]
HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=nodes)
            for lr, nodes in itertools.product([0.1], [15, 31])]


def make(model, params, seed=0):
    if model == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed, **params)
    if model == "rf_default":     # notebooks 03/09
        return RandomForestClassifier(n_estimators=100, class_weight="balanced", min_samples_leaf=2,
                                      n_jobs=-1, random_state=seed)
    if model == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, early_stopping=True, class_weight="balanced",
                                              random_state=seed, **params)
    raise ValueError(model)


def proba(m, X):
    P = np.zeros((len(X), len(CLASSES)))
    p = m.predict_proba(X)
    for j, c in enumerate(m.classes_):
        P[:, int(np.flatnonzero(CLASSES == c)[0])] = p[:, j]
    return P


def macro_f1(y, P, w=None):
    w = np.ones(len(CLASSES)) if w is None else w
    return f1_score(y, CLASSES[(P * w).argmax(1)], labels=CLASSES, average="macro", zero_division=0)


def learn_class_weights(y, P, grid=np.exp(np.linspace(-1.5, 1.5, 13)), rounds=3):
    """Coordinate search for per-class weights maximizing macro-F1 of argmax(P * w)."""
    w = np.ones(len(CLASSES))
    best = macro_f1(y, P, w)
    for _ in range(rounds):
        for c in range(len(CLASSES)):
            for g in grid:
                trial = w.copy()
                trial[c] = g
                score = macro_f1(y, P, trial)
                if score > best + 1e-9:
                    best, w = score, trial
    return w / w[0], best


def nested_tune(T, cols, fold_of, model, grid, tag, verbose=True):
    """Returns DataFrame of outer probabilities for the pool rows, plus a log per fold."""
    pool = ((T["purity"] >= 0.7) & T["activity_name"].isin(S.ACTIVITIES)).to_numpy()
    idx = np.flatnonzero(pool)
    y = T["activity_name"].to_numpy()
    subj = T["subjectID"].to_numpy()
    P_out = np.zeros((len(T), len(CLASSES)))
    P_w = np.zeros((len(T), len(CLASSES)))
    log = []
    for k in np.unique(fold_of):
        path = OUT / f"{tag}__f{k}.pkl"
        if path.exists():
            res = pickle.loads(path.read_bytes())
        else:
            t0 = time.perf_counter()
            tr = idx[fold_of[idx] != k]
            te = idx[fold_of[idx] == k]
            inner = list(GroupKFold(4).split(tr, groups=subj[tr]))
            scores, oof = [], []
            for params in grid:
                P_in = np.zeros((len(tr), len(CLASSES)))
                for itr, ite in inner:
                    m = make(model, params).fit(T.iloc[tr[itr]][cols], y[tr[itr]])
                    P_in[ite] = proba(m, T.iloc[tr[ite]][cols])
                scores.append(macro_f1(y[tr], P_in))
                oof.append(P_in)
            b = int(np.argmax(scores))
            w, inner_w = learn_class_weights(y[tr], oof[b])
            m = make(model, grid[b]).fit(T.iloc[tr][cols], y[tr])
            P_te = proba(m, T.iloc[te][cols])
            res = {"te": te, "P": P_te, "params": grid[b], "inner_scores": scores, "weights": w,
                   "inner_best": scores[b], "inner_weighted": inner_w, "seconds": time.perf_counter() - t0}
            path.write_bytes(pickle.dumps(res))
        P_out[res["te"]] = res["P"]
        P_w[res["te"]] = res["P"] * res["weights"]
        log.append({"fold": k, **{f"best {p}": v for p, v in res["params"].items()},
                    "inner macro-F1": res["inner_best"], "inner macro-F1 weighted": res["inner_weighted"],
                    "minutes": res["seconds"] / 60,
                    **{f"w {c}": wc for c, wc in zip(CLASSES, res["weights"])}})
        if verbose:
            print(tag, "fold", k, "done", flush=True)
    return pd.DataFrame(P_out[idx], index=idx, columns=CLASSES), pd.DataFrame(P_w[idx], index=idx, columns=CLASSES), pd.DataFrame(log)


def default_cv(T, cols, fold_of, seed=0):
    """The untuned RF of notebooks 03/09 on the same folds and pool."""
    pool = ((T["purity"] >= 0.7) & T["activity_name"].isin(S.ACTIVITIES)).to_numpy()
    idx = np.flatnonzero(pool)
    y = T["activity_name"].to_numpy()
    P = np.zeros((len(T), len(CLASSES)))
    for k in np.unique(fold_of):
        tr, te = idx[fold_of[idx] != k], idx[fold_of[idx] == k]
        m = make("rf_default", {}, seed).fit(T.iloc[tr][cols], y[tr])
        P[te] = proba(m, T.iloc[te][cols])
    return pd.DataFrame(P[idx], index=idx, columns=CLASSES)
