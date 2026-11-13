"""Detection post-processing, episode-level evaluation (S10) and hierarchical severity (S11).

Detection windows are the windows used everywhere for detection (FoG share > 0.5
or 0); the partly-FoG windows at episode boundaries have no detector output.
"Consecutive" therefore means consecutive among the available windows of a
recording, in time order, which stays causal (only the current and earlier
windows are used).
"""

import numpy as np
import pandas as pd

import severity as S
from data import FS, WIN, _episodes, load_sensor_data

WIN_S = WIN / FS


# ------------------------------------------------------------ post-processing
def consecutive_rule(flags, recording, k):
    """Flag a window only if it and the k-1 previous available windows of the same recording are flagged."""
    flags = np.asarray(flags, dtype=bool)
    if k <= 1:
        return flags.copy()
    s = pd.Series(flags.astype(int))
    run = s.groupby(np.asarray(recording)).transform(lambda x: x.rolling(k, min_periods=k).sum())
    return (run >= k).to_numpy()


# ---------------------------------------------------------- episode metrics
def episode_times():
    """Onset, offset (s) and recording of every annotated FoG episode."""
    fog_star = load_sensor_data()
    ep = _episodes(fog_star)
    d = pd.DataFrame({"episode": ep, "t": fog_star["timestamp"].to_numpy(),
                      "recording": fog_star["recording"].to_numpy()})
    d = d[d["episode"] >= 0]
    out = d.groupby("episode").agg(recording=("recording", "first"), onset=("t", "min"), offset=("t", "max"))
    out["duration"] = out["offset"] - out["onset"] + 1 / FS
    return out


def episode_metrics(win, flags, episodes, lead=4.0):
    """Episode-level detection metrics.

    ``win``: detection windows (recording, t_start, fog_share) in table order.
    An episode is detected when a flagged window starts in [onset - lead, offset).
    Delay = end of the first such window - onset (< 0: flagged before onset).
    False episodes = runs of consecutive flagged non-FoG windows that do not
    touch any episode's search interval; rate per minute of non-FoG time.
    """
    flags = np.asarray(flags, dtype=bool)
    rec = win["recording"].to_numpy()
    t0 = win["t_start"].to_numpy()
    rows = []
    near = np.zeros(len(win), dtype=bool)
    for e, r in episodes.iterrows():
        inside = (rec == r["recording"]) & (t0 >= r["onset"] - lead) & (t0 < r["offset"])
        near |= inside
        hit = inside & flags
        if hit.any():
            delay = t0[hit].min() + WIN_S - r["onset"]
            rows.append({"episode": e, "detected": True, "delay": delay})
        else:
            rows.append({"episode": e, "detected": False, "delay": np.nan})
    ep = pd.DataFrame(rows).set_index("episode")
    # false episodes: consecutive flagged non-FoG windows away from all episodes
    cand = flags & (win["fog_share"].to_numpy() == 0) & ~near
    false_runs, single = 0, 0
    prev_rec, prev_t, run_len = None, None, 0
    for i in np.flatnonzero(cand):
        if prev_rec == rec[i] and abs(t0[i] - prev_t - 0.5) < 1e-6:
            run_len += 1
        else:
            if run_len:
                false_runs += 1
                single += run_len == 1
            run_len = 1
        prev_rec, prev_t = rec[i], t0[i]
    if run_len:
        false_runs += 1
        single += run_len == 1
    minutes_normal = (win["fog_share"].to_numpy() == 0).sum() * 0.5 / 60
    d = ep["delay"]
    return {
        "episodes detected": ep["detected"].mean(),
        "flagged before onset": (d < 0).mean(),
        "within 0.5 s of onset": ((d >= 0) & (d <= 0.5)).mean(),
        "later": (d > 0.5).mean(),
        "missed": 1 - ep["detected"].mean(),
        "median delay (s)": d.median(),
        "false episodes": false_runs,
        "false episodes per min": false_runs / minutes_normal,
        "share single-window false episodes": single / false_runs if false_runs else np.nan,
    }, ep


# ------------------------------------------------------- hierarchical severity
def hierarchical_loso(table, train_rows, predict_rows, features, seed=0):
    """Two-stage severity: P(akinetic) from a moving-vs-akinesia RF, then
    P(shuffling | moving) from an RF trained on the moving (grade 1-2) windows.
    Returns (n, 3) probabilities for grades 1, 2, 3, LOSO over participants."""
    train_rows, predict_rows = np.asarray(train_rows), np.asarray(predict_rows)
    subj_tr = table.loc[train_rows, "subjectID"].to_numpy()
    subj_pr = table.loc[predict_rows, "subjectID"].to_numpy()
    proba = np.zeros((len(predict_rows), 3))
    for s in np.unique(subj_pr):
        tr = train_rows[subj_tr != s]
        te_mask = subj_pr == s
        te = predict_rows[te_mask]
        y = table.loc[tr, "severity"].to_numpy()
        X_tr, X_te = table.loc[tr, features], table.loc[te, features]
        a = S.make_rf(seed).fit(X_tr, (y == 3).astype(int))
        p_akin = a.predict_proba(X_te)[:, list(a.classes_).index(1)]
        kin = y < 3
        b = S.make_rf(seed).fit(X_tr[kin], y[kin])
        pb = b.predict_proba(X_te)
        p_shuf = pb[:, list(b.classes_).index(1)]
        proba[te_mask] = np.column_stack([(1 - p_akin) * p_shuf, (1 - p_akin) * (1 - p_shuf), p_akin])
    return proba


def stage_scores(y, proba):
    """Balanced accuracy of the two binary decisions, as in Ielo et al. 2026:
    moving (1-2) vs akinesia (3) on all FoG windows, and shuffling vs trembling on
    the truly moving windows (decided by P(1) vs P(2))."""
    from sklearn.metrics import balanced_accuracy_score
    y = np.asarray(y)
    pred_akin = proba[:, 2] > proba[:, :2].sum(axis=1)
    a = balanced_accuracy_score(y == 3, pred_akin)
    kin = y < 3
    pred_shuf = proba[kin, 0] > proba[kin, 1]
    b = balanced_accuracy_score(y[kin] == 1, pred_shuf)
    return {"BA moving vs akinesia": a, "BA shuffling vs trembling": b}
