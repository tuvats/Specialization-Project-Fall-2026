"""FoG severity estimation with and without activity context (notebook 10).

Severity is FoG-STAR's per-sample grade, treated as ordinal:
1 = shuffling < 2 = trembling < 3 = akinesia. A window is a FoG window when
more than half of its samples are FoG; its grade is the majority grade of its
FoG samples. Evaluation is leave-one-subject-out (LOSO).

Leakage rules
-------------
* A severity model never sees windows of the participant it predicts.
* Predicted activity (condition M2) for a test participant s comes from an
  activity classifier trained without s. The predicted activity used as a
  TRAINING input is itself out-of-fold (inner GroupKFold over the remaining
  participants), so training and test inputs have the same error profile.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             f1_score, mean_absolute_error)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import RESULTS_DIR

GRADES = np.array([1, 2, 3])
ACTIVITIES = ["Walk", "Turn left", "Turn right", "Stand", "Sit", "Sit-to-stand", "Stand-to-sit"]


# ------------------------------------------------------------------- models
def make_rf(random_state=0):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  min_samples_leaf=5, n_jobs=-1, random_state=random_state)


def make_svm(random_state=0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                             probability=True, random_state=random_state))


def make_activity_rf():
    """Activity classifier of notebooks 03/S2."""
    return RandomForestClassifier(n_estimators=100, class_weight="balanced", min_samples_leaf=2,
                                  n_jobs=-1, random_state=0)


class OrdinalClassifier(ClassifierMixin, BaseEstimator):
    """Frank & Hall (2001): K-1 binary models for P(y > k), combined into class probabilities."""

    def __init__(self, base):
        self.base = base

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.models_ = [clone(self.base).fit(X, (y > k).astype(int)) for k in self.classes_[:-1]]
        return self

    def predict_proba(self, X):
        greater = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        greater = np.minimum.accumulate(greater, axis=1)  # enforce P(y>1) >= P(y>2)
        upper = np.column_stack([np.ones(len(greater)), greater])
        lower = np.column_stack([greater, np.zeros(len(greater))])
        p = np.clip(upper - lower, 0, None)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


MODELS = {
    "RF": make_rf,
    "SVM": make_svm,
    "Ordinal RF": lambda random_state=0: OrdinalClassifier(make_rf(random_state)),
}


# ------------------------------------------------------------------ metrics
def severity_metrics(truth, pred, labels=GRADES):
    truth, pred = np.asarray(truth), np.asarray(pred)
    return {
        "n": len(truth),
        "macro_F1": f1_score(truth, pred, labels=labels, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(truth, pred),
        "accuracy": accuracy_score(truth, pred),
        "MAE": mean_absolute_error(truth, pred),
        "QWK": cohen_kappa_score(truth, pred, labels=labels, weights="quadratic"),
    }


def participant_bootstrap(df, pred_a, pred_b, metric="macro_F1", n_boot=2000, seed=0,
                          truth="severity", group="subjectID", labels=GRADES):
    """Bootstrap over participants of metric(b) - metric(a); returns (diff, low, high, p>0)."""
    rng = np.random.default_rng(seed)
    subjects = df[group].unique()
    by_subject = {s: np.flatnonzero(df[group].to_numpy() == s) for s in subjects}
    t = df[truth].to_numpy()
    a, b = np.asarray(pred_a), np.asarray(pred_b)
    point = severity_metrics(t, b, labels)[metric] - severity_metrics(t, a, labels)[metric]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([by_subject[s] for s in rng.choice(subjects, len(subjects))])
        diffs.append(severity_metrics(t[idx], b[idx], labels)[metric]
                     - severity_metrics(t[idx], a[idx], labels)[metric])
    diffs = np.array(diffs)
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), (diffs > 0).mean()


def per_participant(df, pred, metric="macro_F1", truth="severity", labels=GRADES):
    rows = {}
    for s, sub in df.groupby("subjectID"):
        rows[s] = severity_metrics(sub[truth], np.asarray(pred)[df.index.get_indexer(sub.index)],
                                   labels)[metric]
    return pd.Series(rows)


# ------------------------------------------------------------- activities
def one_hot_activity(names):
    names = pd.Series(np.asarray(names))
    return pd.DataFrame({f"act_{a}": (names == a).astype(float).to_numpy() for a in ACTIVITIES})


# Merged activity classes (supplementary S8). Each maps the 7 annotated activities to fewer classes.
MERGES = {
    "7 classes": {a: a for a in ACTIVITIES},
    "5 classes": {"Walk": "Walk", "Turn left": "Turn left", "Turn right": "Turn right", "Stand": "Stand",
                  "Sit": "Sit/transition", "Sit-to-stand": "Sit/transition", "Stand-to-sit": "Sit/transition"},
    "4 classes": {"Walk": "Walk", "Turn left": "Turn", "Turn right": "Turn", "Stand": "Stand",
                  "Sit": "Sit/transition", "Sit-to-stand": "Sit/transition", "Stand-to-sit": "Sit/transition"},
}


def classes_of(mapping=None):
    if mapping is None:
        return list(ACTIVITIES)
    return list(dict.fromkeys(mapping[a] for a in ACTIVITIES))


def map_labels(names, mapping=None):
    names = pd.Series(np.asarray(names))
    return names.to_numpy() if mapping is None else names.map(mapping).to_numpy()


def activity_pool(table):
    """Windows used to train activity classifiers (purity >= 0.7, labelled; as notebook 03)."""
    return table[(table["purity"] >= 0.7) & (table["activity_name"].isin(ACTIVITIES))]


def _proba_frame(model, X, classes=None):
    classes = ACTIVITIES if classes is None else classes
    p = pd.DataFrame(0.0, index=range(len(X)), columns=[f"pact_{a}" for a in classes])
    proba = model.predict_proba(X)
    for j, c in enumerate(model.classes_):
        p[f"pact_{c}"] = proba[:, j]
    return p


def predicted_activity_by_subject(table, features, train_rows, force=False,
                                  cache_name="severity_activity_probs.pkl", mapping=None):
    """Activity probabilities without leakage, cached to disk.

    Returns ``{subject: (test_probs, train_probs)}`` where ``test_probs`` covers
    all windows of ``subject`` (model trained without it) and ``train_probs``
    covers ``train_rows`` (table indices of the severity training windows, other
    participants), predicted out-of-fold by an inner GroupKFold(5) that also
    excludes ``subject``.
    """
    path = RESULTS_DIR / cache_name
    if path.exists() and not force:
        return pd.read_pickle(path)
    pool = activity_pool(table)
    classes = classes_of(mapping)
    lab = lambda d: map_labels(d["activity_name"], mapping)
    out = {}
    for s in table["subjectID"].unique():
        pool_s = pool[pool["subjectID"] != s]
        model = make_activity_rf().fit(pool_s[features], lab(pool_s))
        test_idx = table.index[table["subjectID"] == s]
        test = _proba_frame(model, table.loc[test_idx, features], classes).set_index(test_idx)
        rows = np.asarray([r for r in train_rows if table.at[r, "subjectID"] != s])
        train = pd.DataFrame(index=rows, columns=test.columns, dtype=float)
        subjects = pool_s["subjectID"].to_numpy()
        for _, held in GroupKFold(5).split(pool_s, groups=subjects):
            held_subjects = set(subjects[held])
            fit_rows = pool_s[~pool_s["subjectID"].isin(held_subjects)]
            inner = make_activity_rf().fit(fit_rows[features], lab(fit_rows))
            r = rows[table.loc[rows, "subjectID"].isin(held_subjects).to_numpy()]
            if len(r):
                train.loc[r] = _proba_frame(inner, table.loc[r, features], classes).to_numpy()
        # FoG participants without labelled pool windows (none expected) fall back to the outer model
        missing = train.index[train.isna().any(axis=1)]
        if len(missing):
            train.loc[missing] = _proba_frame(model, table.loc[missing, features], classes).to_numpy()
        out[s] = (test, train)
        print(f"activity model without {s} done", flush=True)
    pd.to_pickle(out, path)
    return out


def activity_oof(table, features, n_splits=5):
    """Out-of-fold activity predictions for every window (GroupKFold by subject); saved to CSV."""
    pool = activity_pool(table)
    out = pd.DataFrame(index=table.index, columns=[f"pact_{a}" for a in ACTIVITIES], dtype=float)
    subjects = table["subjectID"].to_numpy()
    for train, test in GroupKFold(n_splits).split(table, groups=subjects):
        held = set(subjects[test])
        p = pool[~pool["subjectID"].isin(held)]
        model = make_activity_rf().fit(p[features], p["activity_name"])
        out.iloc[test] = _proba_frame(model, table.iloc[test][features]).to_numpy()
    out["activity_pred"] = out.idxmax(axis=1).str.replace("pact_", "")
    result = pd.concat([table[["recording", "subjectID", "t_start", "activity_name", "purity"]], out], axis=1)
    result.to_csv(RESULTS_DIR / "activity_oof.csv", index=False)
    return result


# ----------------------------------------------------------- LOSO training
def design(table, rows, features, condition, act_probs=None):
    """Input matrix for ``rows`` (table indices) under a condition.

    M0 features only; M1 + one-hot true activity; M2 + predicted activity
    probabilities (``act_probs`` indexed like ``rows``).
    """
    X = table.loc[rows, features].reset_index(drop=True)
    true_act = one_hot_activity(table.loc[rows, "activity_name"])
    pred_act = None if act_probs is None else act_probs.loc[rows].reset_index(drop=True).astype(float)
    return {
        "M0": lambda: X,
        "M1": lambda: pd.concat([X, true_act], axis=1),
        "M2": lambda: pd.concat([X, pred_act], axis=1),
    }[condition]()


def augmented_features(table, X_raw, rows, features, aug, seed, force=False):
    """Features of one augmented copy of each window in ``rows`` (cached).

    Augmenting a window does not depend on any other window, so copies can be
    made once for all rows; ``loso_predict`` then only adds the copies of the
    *training* participants, keeping test windows original.
    """
    from cnn_experiments import AUGS
    from data import to_sensor_dict
    from imu_features import extract_features

    path = RESULTS_DIR / "severity_aug" / f"{aug}__s{seed}.csv"
    if path.exists() and not force:
        return pd.read_csv(path, index_col=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.asarray(rows)
    raw = AUGS[aug](X_raw[rows], seed=10_000 + seed)
    feat = extract_features(to_sensor_dict(raw))[features]
    feat.index = rows
    feat.to_csv(path)
    return feat


def loso_predict(table, train_rows, predict_rows, features, condition, model_factory,
                 activity_probs=None, seed=0, augmented=()):
    """Severity probabilities (n, 3) for ``predict_rows``.

    For each participant s in ``predict_rows`` a model is trained on the
    ``train_rows`` of all other participants and applied to s's rows.
    ``augmented`` is a sequence of feature frames (indexed by table row, from
    ``augmented_features``); their training-participant rows are added as extra
    training samples with the original row's grade and activity inputs.
    """
    train_rows = np.asarray(train_rows)
    predict_rows = np.asarray(predict_rows)
    proba = np.zeros((len(predict_rows), 3))
    subj_train = table.loc[train_rows, "subjectID"].to_numpy()
    subj_pred = table.loc[predict_rows, "subjectID"].to_numpy()
    for s in np.unique(subj_pred):
        tr = train_rows[subj_train != s]
        te_mask = subj_pred == s
        te = predict_rows[te_mask]
        if activity_probs is not None:
            test_p, train_p = activity_probs[s]
            probs = pd.concat([train_p.loc[tr], test_p.loc[te]])
        else:
            probs = None
        X_tr = design(table, tr, features, condition, probs)
        X_te = design(table, te, features, condition, probs)
        y_tr = table.loc[tr, "severity"].to_numpy()
        if len(augmented):
            parts, ys = [X_tr], [y_tr]
            for feat in augmented:
                aug_table = table.loc[tr].copy()
                aug_table[features] = feat.loc[tr, features].to_numpy()
                parts.append(design(aug_table, tr, features, condition, probs))
                ys.append(y_tr)
            X_tr, y_tr = pd.concat(parts, ignore_index=True), np.concatenate(ys)
        model = model_factory(random_state=seed).fit(X_tr, y_tr)
        p = model.predict_proba(X_te)
        for j, c in enumerate(model.classes_):
            proba[te_mask, int(c) - 1] = p[:, j]
    return proba


def loso_seeds(table, train_rows, predict_rows, features, condition, model_factory, seeds,
               activity_probs=None, augmented_by_seed=None, cache=None, force=False):
    """``loso_predict`` for several seeds; returns the list of per-seed probabilities.

    Averaging the returned list over seeds equals one larger forest. With
    ``cache`` (a short name) each seed's probabilities are saved as
    ``results/fogstar/severity_cache/<cache>_s<seed>.npy`` and reused; pass
    ``force=True`` after changing data, features or the model. ``augmented_by_seed``
    maps a seed to the ``augmented`` argument of ``loso_predict``.
    """
    folder = RESULTS_DIR / "severity_cache"
    out = []
    for seed in seeds:
        path = None if cache is None else folder / f"{cache}_s{seed}.npy"
        if path is not None and path.exists() and not force:
            p = np.load(path)
            assert p.shape == (len(predict_rows), 3), f"stale cache {path}"
        else:
            aug = () if augmented_by_seed is None else augmented_by_seed[seed]
            p = loso_predict(table, train_rows, predict_rows, features, condition, model_factory,
                             activity_probs=activity_probs, seed=seed, augmented=aug)
            if path is not None:
                folder.mkdir(parents=True, exist_ok=True)
                np.save(path, p)
        out.append(p)
    return out


def episode_cv_predict(table, rows, features, condition, model_factory, act_frame=None,
                       n_splits=5, seed=0):
    """Within-participant evaluation: StratifiedGroupKFold over *episodes*.

    Participants appear in both training and test data, but no episode is
    split between them (overlapping windows of one episode stay together).
    ``act_frame`` holds predicted activity probabilities indexed by table row
    that never saw the window's participant (``activity_oof``), for M2.
    Returns (proba (n, 3), fold number per row).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    rows = np.asarray(rows)
    y = table.loc[rows, "severity"].to_numpy()
    episodes = table.loc[rows, "episode_id"].to_numpy()
    proba = np.zeros((len(rows), 3))
    fold_of = np.zeros(len(rows), dtype=int)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(cv.split(rows, y, groups=episodes), start=1):
        assert not set(episodes[tr]) & set(episodes[te])
        X_tr = design(table, rows[tr], features, condition, act_frame)
        X_te = design(table, rows[te], features, condition, act_frame)
        model = model_factory(random_state=seed).fit(X_tr, y[tr])
        p = model.predict_proba(X_te)
        for j, c in enumerate(model.classes_):
            proba[te, int(c) - 1] = p[:, j]
        fold_of[te] = k
    return proba, fold_of


def majority_baseline(table, train_rows, predict_rows):
    train_rows, predict_rows = np.asarray(train_rows), np.asarray(predict_rows)
    subj_train = table.loc[train_rows, "subjectID"].to_numpy()
    pred = np.zeros(len(predict_rows), dtype=int)
    for s in table.loc[predict_rows, "subjectID"].unique():
        m = table.loc[predict_rows, "subjectID"].to_numpy() == s
        pred[m] = table.loc[train_rows[subj_train != s], "severity"].mode().iloc[0]
    return pred


# -------------------------------------------------------------- episodes
def episode_predictions(df, proba, ordinal=False):
    """One grade per episode from averaged window probabilities.

    ``ordinal`` uses the rounded expected grade instead of the argmax.
    """
    p = pd.DataFrame(proba, columns=GRADES, index=df.index)
    p["episode_id"] = df["episode_id"].to_numpy()
    mean = p.groupby("episode_id")[list(GRADES)].mean()
    info = df.groupby("episode_id").agg(subjectID=("subjectID", "first"),
                                        severity=("episode_severity", "first"),
                                        activity=("activity_name", lambda a: a.mode().iloc[0]),
                                        windows=("episode_id", "size"))
    if ordinal:
        info["pred"] = np.clip(np.rint(mean.to_numpy() @ GRADES), 1, 3).astype(int)
    else:
        info["pred"] = GRADES[mean.to_numpy().argmax(axis=1)]
    return info
