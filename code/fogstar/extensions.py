"""Follow-up experiments (notebooks in notebooks/FoG-STAR and its supplementary/ folder).

08  activity context for FoG *detection* (true and predicted activity, SVM and RF)
S3  activity-specific severity models (route each window to a turning / other model)
S4  severity per episode from episode-level features
S5  personalization: calibrate on a participant's first episode
S6  window length (1, 2, 4 s) for severity estimation
09  activity classification with temporal context (and its effect downstream)

All evaluations keep participants apart exactly as in notebooks 05-13.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import severity as S
from data import (FS, RESULTS_DIR, SIGNAL_COLUMNS, STEP, _episodes, load_sensor_data,
                  to_sensor_dict)
from detection import detection_metrics, fog_probability
from imu_features import extract_features

TURN = ("Turn left", "Turn right")
ACTIVITY_CODES = {0: "Unlabeled", 1: "Walk", 2: "Sit", 3: "Stand", 4: "Sit-to-stand",
                  5: "Stand-to-sit", 6: "Turn right", 7: "Turn left"}


# =========================================================== 08 detection
def detection_activity_probs(data, features, splits):
    """Predicted activity probabilities for the detection rows without leakage.

    For every outer fold: test rows get an activity RF trained on the training
    participants; training rows get out-of-fold probabilities from an inner
    GroupKFold(4) over the training participants. Returns {fold: (train_df, test_df)}
    indexed by row position in ``data``.
    """
    groups = data["subjectID"].to_numpy()
    labelled = ((data["purity"] >= 0.7) & data["activity_name"].isin(S.ACTIVITIES)).to_numpy()
    out = {}
    for k, (train, test) in enumerate(splits, start=1):
        pool = train[labelled[train]]
        model = S.make_activity_rf().fit(data.iloc[pool][features], data.iloc[pool]["activity_name"])
        te = S._proba_frame(model, data.iloc[test][features]).set_index(test)
        tr = pd.DataFrame(index=train, columns=te.columns, dtype=float)
        for itr, ite in GroupKFold(4).split(train, groups=groups[train]):
            ipool = train[itr][labelled[train[itr]]]
            m = S.make_activity_rf().fit(data.iloc[ipool][features], data.iloc[ipool]["activity_name"])
            tr.loc[train[ite]] = S._proba_frame(m, data.iloc[train[ite]][features]).to_numpy()
        out[k] = (tr, te)
    return out


def detection_design(data, rows, features, condition, probs=None):
    X = data.iloc[rows][features].reset_index(drop=True)
    true_act = S.one_hot_activity(data.iloc[rows]["activity_name"])
    pred_act = None if probs is None else probs.loc[rows].reset_index(drop=True).astype(float)
    return {"D0": lambda: X,
            "D1": lambda: pd.concat([X, true_act], axis=1),
            "D2": lambda: pd.concat([X, pred_act], axis=1),
            "A_true": lambda: true_act,
            "A_pred": lambda: pred_act}[condition]()


def detection_cv(data, features, splits, condition, factory, act_probs=None):
    y = data["y"].to_numpy()
    p = np.full(len(y), np.nan)
    for k, (train, test) in enumerate(splits, start=1):
        probs = None
        if act_probs is not None:
            tr_p, te_p = act_probs[k]
            probs = pd.concat([tr_p, te_p])
        model = factory().fit(detection_design(data, train, features, condition, probs), y[train])
        p[test] = fog_probability(model, detection_design(data, test, features, condition, probs))
    return p


def auc_bootstrap(y, groups, p_a, p_b, n_boot=1000, seed=0, metric=roc_auc_score):
    """Participant bootstrap of metric(b) - metric(a); returns (diff, low, high, P(b better))."""
    rng = np.random.default_rng(seed)
    subjects = np.unique(groups)
    idx_of = {s: np.flatnonzero(groups == s) for s in subjects}
    point = metric(y, p_b) - metric(y, p_a)
    diffs = []
    while len(diffs) < n_boot:
        idx = np.concatenate([idx_of[s] for s in rng.choice(subjects, len(subjects))])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(metric(y[idx], p_b[idx]) - metric(y[idx], p_a[idx]))
    diffs = np.array(diffs)
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), (diffs > 0).mean()


# =========================================================== S3 routing
def route(names):
    return np.where(np.isin(np.asarray(names), TURN), "turn", "other")


def loso_routed(table, rows, features, mode, seed=0, activity_probs=None, min_rows=30):
    """Severity probabilities from one RF per activity group (turning / other).

    ``mode`` "true": training and test windows are routed by annotated activity.
    ``mode`` "pred": both are routed by predicted activity (argmax of the
    leakage-free probabilities of ``predicted_activity_by_subject``).
    A group with fewer than ``min_rows`` training windows or a single grade falls
    back to a global model trained on all training windows.
    """
    rows = np.asarray(rows)
    subj = table.loc[rows, "subjectID"].to_numpy()
    proba = np.zeros((len(rows), 3))
    used = []
    for s in np.unique(subj):
        tr, te_mask = rows[subj != s], subj == s
        te = rows[te_mask]
        if mode == "true":
            g_tr, g_te = route(table.loc[tr, "activity_name"]), route(table.loc[te, "activity_name"])
        else:
            test_p, train_p = activity_probs[s]
            name = lambda P: P.idxmax(axis=1).str.replace("pact_", "").to_numpy()
            g_tr, g_te = route(name(train_p.loc[tr])), route(name(test_p.loc[te]))
        y_tr = table.loc[tr, "severity"].to_numpy()
        glob = S.make_rf(seed).fit(table.loc[tr, features], y_tr)
        p_te = np.zeros((len(te), 3))
        for g in np.unique(g_te):
            m_te = g_te == g
            m_tr = g_tr == g
            if m_tr.sum() >= min_rows and len(np.unique(y_tr[m_tr])) > 1:
                model = S.make_rf(seed).fit(table.loc[tr[m_tr], features], y_tr[m_tr])
                used.append((s, g, "group"))
            else:
                model = glob
                used.append((s, g, "global"))
            p = model.predict_proba(table.loc[te[m_te], features])
            for j, c in enumerate(model.classes_):
                p_te[m_te, int(c) - 1] = p[:, j]
        proba[te_mask] = p_te
    return proba, pd.DataFrame(used, columns=["subject", "group", "model"])


# =========================================================== S4 episodes
def episode_durations():
    """Duration in seconds of every episode (global ids as in ``build_raw_windows``)."""
    ep = _episodes(load_sensor_data())
    counts = pd.Series(ep[ep >= 0]).value_counts().sort_index()
    return counts / FS


def episode_table(sev, features, act_probs=None):
    """One row per episode: mean/std/min/max of the window features, duration,
    number of windows, true activity shares and (optionally) mean predicted
    activity probabilities (from the model that never saw the participant)."""
    g = sev.groupby("episode_id")
    agg = g[features].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    info = g.agg(subjectID=("subjectID", "first"), severity=("episode_severity", "first"),
                 n_windows=("severity", "size"))
    dur = episode_durations()
    info["duration_s"] = dur.reindex(info.index).to_numpy()
    shares = pd.crosstab(sev["episode_id"], sev["activity_name"], normalize="index")
    shares = shares.reindex(columns=S.ACTIVITIES, fill_value=0).add_prefix("share_")
    out = pd.concat([info, agg, shares], axis=1)
    if act_probs is not None:
        test_p = pd.concat([act_probs[s][0] for s in act_probs]).sort_index()
        pp = test_p.loc[sev.index].groupby(sev["episode_id"].to_numpy()).mean().add_prefix("mean_")
        out = pd.concat([out, pp], axis=1)
    return out


def make_episode_rf(random_state=0):
    return RandomForestClassifier(n_estimators=500, class_weight="balanced", min_samples_leaf=2,
                                  n_jobs=-1, random_state=random_state)


def loso_episodes(ep, columns, seed=0):
    y = ep["severity"].to_numpy()
    subj = ep["subjectID"].to_numpy()
    proba = np.zeros((len(ep), 3))
    for s in np.unique(subj):
        tr, te = subj != s, subj == s
        model = make_episode_rf(seed).fit(ep.loc[tr, columns], y[tr])
        p = model.predict_proba(ep.loc[te, columns])
        for j, c in enumerate(model.classes_):
            proba[te, int(c) - 1] = p[:, j]
    return proba


# =========================================================== S5 calibration
def calibration_split(sev, k=1):
    """For participants with more than k episodes: first k episodes (by episode id,
    i.e. recording order) are calibration, the rest test. Returns (calib_rows, test_rows)
    as table indices."""
    calib, test = [], []
    for s, sub in sev.groupby("subjectID"):
        eps = np.sort(sub["episode_id"].unique())
        if len(eps) <= k:
            continue
        calib.append(sub.index[sub["episode_id"].isin(eps[:k])])
        test.append(sub.index[~sub["episode_id"].isin(eps[:k])])
    return np.concatenate(calib), np.concatenate(test)


def personalized_predict(table, sev_rows, calib_rows, test_rows, features, weight, seed=0):
    """Train on all other participants plus the test participant's calibration
    windows (sample weight ``weight``), predict the participant's test windows.
    weight=0 gives the plain LOSO model on the same test windows."""
    sev_rows, calib_rows, test_rows = map(np.asarray, (sev_rows, calib_rows, test_rows))
    subj_all = table.loc[sev_rows, "subjectID"].to_numpy()
    subj_test = table.loc[test_rows, "subjectID"].to_numpy()
    proba = np.zeros((len(test_rows), 3))
    for s in np.unique(subj_test):
        others = sev_rows[subj_all != s]
        own = calib_rows[table.loc[calib_rows, "subjectID"].to_numpy() == s]
        tr = others if weight == 0 else np.r_[others, own]
        w = np.r_[np.ones(len(others)), np.full(len(tr) - len(others), float(weight))]
        model = S.make_rf(seed).fit(table.loc[tr, features], table.loc[tr, "severity"], sample_weight=w)
        m = subj_test == s
        p = model.predict_proba(table.loc[test_rows[m], features])
        for j, c in enumerate(model.classes_):
            proba[m, int(c) - 1] = p[:, j]
    return proba


# =========================================================== S6 windows
def build_windows(win_s, step=STEP):
    """Windows of ``win_s`` seconds (0.5-s step) with features and labels, as in
    notebook 02 / ``data.build_raw_windows`` but for any window length."""
    fog_star = load_sensor_data()
    episode = _episodes(fog_star)
    grade = fog_star["fog_severity"].to_numpy().astype(int)
    fog = fog_star["fog"].to_numpy().astype(int)
    act = fog_star["activity"].to_numpy().astype(int)
    ep_grade = (pd.Series(grade[episode >= 0]).groupby(episode[episode >= 0])
                .agg(lambda g: np.bincount(g).argmax()))
    L = int(round(win_s * FS))
    positions, meta = [], []
    for rec_id, rec in fog_star.groupby("recording"):
        rows = rec.index.to_numpy()
        for s0 in range(0, len(rows) - L + 1, step):
            idx = rows[s0:s0 + L]
            positions.append(idx)
            g = grade[idx][grade[idx] > 0]
            e = episode[idx][episode[idx] >= 0]
            counts = np.bincount(act[idx], minlength=8)   # ties -> lowest code, as notebook 02
            ep = np.bincount(e).argmax() if len(e) else -1
            meta.append({"recording": rec_id, "subjectID": rec["subjectID"].iloc[0],
                         "fog_share": fog[idx].mean(),
                         "severity": np.bincount(g).argmax() if len(g) else 0,
                         "episode_id": ep, "episode_severity": int(ep_grade[ep]) if ep >= 0 else 0,
                         "activity_raw": counts.argmax(), "purity": counts.max() / L})
    X = fog_star[SIGNAL_COLUMNS].to_numpy(dtype=np.float32)[np.asarray(positions)]
    feats = extract_features(to_sensor_dict(X))
    table = pd.concat([pd.DataFrame(meta), feats], axis=1)
    table["activity_name"] = table.pop("activity_raw").map(ACTIVITY_CODES)
    return table, list(feats.columns)


# =========================================================== 09 activity
def context_features(table, features, blocks=((1, 4), (5, 8))):
    """Causal context: mean of each feature over earlier windows of the same recording.

    ``(a, b)`` averages the windows a..b steps back (0.5 s per step), e.g. (1, 4)
    covers the 2 s before the current window and (5, 8) the 2 s before that.
    Only past windows are used, so the features are available in real time.
    Missing at the start of a recording (NaN, handled by the random forest).
    """
    g = table.groupby("recording")[features]
    parts = []
    for a, b in blocks:
        shifted = [g.shift(k) for k in range(a, b + 1)]
        mean = sum(s.fillna(0) for s in shifted) / sum(s.notna().astype(float) for s in shifted).replace(0, np.nan)
        parts.append(mean.add_prefix(f"ctx{a}-{b}_"))
    return pd.concat(parts, axis=1)


def tilt_features(table):
    """Inclination of the back and ankle sensors from the mean acceleration vector
    (pitch and roll in degrees) and their change versus 2 s earlier."""
    out = {}
    for s in ("back", "ankleL", "ankleR"):
        x, y, z = (table[f"{s}_acc_{a}_mean"] for a in "xyz")
        out[f"{s}_pitch"] = np.degrees(np.arctan2(x, np.sqrt(y ** 2 + z ** 2)))
        out[f"{s}_roll"] = np.degrees(np.arctan2(y, z))
    out = pd.DataFrame(out, index=table.index)
    prev = out.groupby(table["recording"]).shift(4)
    return pd.concat([out, (out - prev).add_prefix("d2s_")], axis=1)


def fold_assignment(table):
    folds = pd.read_csv(RESULTS_DIR / "folds.csv").set_index("subjectID")["fold"]
    return table["subjectID"].map(folds).to_numpy()


def nested_fog_probability(table, features, fold_of):
    """FoG probability from an RF detector for every window, without leakage.

    {fold: (train_series, test_series)}: test windows from a detector trained on the
    training participants' detection windows (FoG share > 0.5 or 0), training
    windows out-of-fold from an inner GroupKFold(4).
    """
    det = ((table["fog_share"] > 0.5) | (table["fog_share"] == 0)).to_numpy()
    y = (table["fog_share"] > 0.5).astype(int).to_numpy()
    subj = table["subjectID"].to_numpy()
    out = {}
    from detection import make_rf as make_det_rf
    for k in np.unique(fold_of):
        tr, te = np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)
        m = make_det_rf().fit(table.iloc[tr[det[tr]]][features], y[tr[det[tr]]])
        test = pd.Series(fog_probability(m, table.iloc[te][features]), index=te)
        train = pd.Series(np.nan, index=tr)
        for itr, ite in GroupKFold(4).split(tr, groups=subj[tr]):
            fit_rows = tr[itr][det[tr[itr]]]
            mi = make_det_rf().fit(table.iloc[fit_rows][features], y[fit_rows])
            train.loc[tr[ite]] = fog_probability(mi, table.iloc[tr[ite]][features])
        out[k] = (train, test)
    return out


def activity_cv(table, cols, fold_of, seed=0, fog_prob=None):
    """Out-of-fold activity probabilities for every window (participant folds).

    Trained on labelled windows with purity >= 0.7 of the training participants.
    ``fog_prob`` (from ``nested_fog_probability``) adds the FoG probability as a feature.
    """
    pool = ((table["purity"] >= 0.7) & table["activity_name"].isin(S.ACTIVITIES)).to_numpy()
    P = pd.DataFrame(0.0, index=table.index, columns=[f"pact_{a}" for a in S.ACTIVITIES])
    for k in np.unique(fold_of):
        tr, te = np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)
        X_tr, X_te = table.iloc[tr][cols].copy(), table.iloc[te][cols].copy()
        if fog_prob is not None:
            X_tr["p_fog"] = fog_prob[k][0].loc[tr].to_numpy()
            X_te["p_fog"] = fog_prob[k][1].loc[te].to_numpy()
        fit = pool[tr]
        m = RandomForestClassifier(n_estimators=100, class_weight="balanced", min_samples_leaf=2,
                                   n_jobs=-1, random_state=seed).fit(X_tr[fit], table.iloc[tr[fit]]["activity_name"])
        P.iloc[te] = S._proba_frame(m, X_te).to_numpy()
    return P


def smooth_causal(P, table, n=4):
    """Average class probabilities over the current and n-1 previous windows."""
    return P.groupby(table["recording"].to_numpy()).transform(lambda c: c.rolling(n, min_periods=1).mean())


def activity_scores(table, P, mask=None):
    """macro-F1 / accuracy on the activity pool (purity >= 0.7, labelled)."""
    from sklearn.metrics import accuracy_score, f1_score
    pool = ((table["purity"] >= 0.7) & table["activity_name"].isin(S.ACTIVITIES)).to_numpy()
    if mask is not None:
        pool = pool & np.asarray(mask)
    truth = table.loc[pool, "activity_name"].to_numpy()
    pred = P.loc[pool].idxmax(axis=1).str.replace("pact_", "").to_numpy()
    return {"macro_F1": f1_score(truth, pred, labels=S.ACTIVITIES, average="macro", zero_division=0),
            "accuracy": accuracy_score(truth, pred), "n": int(pool.sum())}
