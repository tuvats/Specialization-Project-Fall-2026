"""Filtering and extra features for activity classification (supplementary S9).

* Filters act on the continuous signal of each recording (not per window), so
  windows have no filter edge effects. Gaps (NaN) are linearly interpolated for
  filtering and set back to NaN afterwards.
* ``extra_features`` adds features aimed at the weak classes (sitting, standing,
  transitions) and at freezing: gravity direction and body acceleration (from a
  0.3-Hz low-pass split), jerk, axis and inter-sensor correlations, dominant
  frequency, spectral entropy and the rotation angle over the window.
* ``nested_selection_cv``: keep the k most important features, ranked by a
  random forest fitted on the training participants of each fold only.
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import severity as S
from data import FS, SIGNAL_COLUMNS, STEP, WIN, load_sensor_data, to_sensor_dict
from imu_features import extract_features

SENSORS = ("ankleL", "ankleR", "back", "wrist")
ACC = {s: [SIGNAL_COLUMNS.index(f"{s}_acc_{a}") for a in "xyz"] for s in SENSORS}
GYRO = {s: [SIGNAL_COLUMNS.index(f"{s}_gyro_{a}") for a in "xyz"] for s in SENSORS}


# ------------------------------------------------------------- filtering
def _filter_recording(values, b, a):
    out = values.copy()
    t = np.arange(len(values))
    for c in range(values.shape[1]):
        v = values[:, c]
        ok = np.isfinite(v)
        if ok.sum() < 30:
            continue
        filled = np.interp(t, t[ok], v[ok])
        f = filtfilt(b, a, filled)
        f[~ok] = np.nan
        out[:, c] = f
    return out


def filtered_signals(fog_star, kind, cutoff, order=4, columns=None):
    """Butterworth filter (zero phase) of ``columns`` per recording; returns an array like SIGNAL_COLUMNS."""
    b, a = butter(order, cutoff, btype=kind, fs=FS)
    cols = list(range(len(SIGNAL_COLUMNS))) if columns is None else columns
    sig = fog_star[SIGNAL_COLUMNS].to_numpy(dtype=float)
    out = sig.copy()
    for _, rec in fog_star.groupby("recording"):
        idx = rec.index.to_numpy()
        out[np.ix_(idx, cols)] = _filter_recording(sig[np.ix_(idx, cols)], b, a)
    return out


def window_positions(fog_star):
    positions = []
    for _, rec in fog_star.groupby("recording"):
        rows = rec.index.to_numpy()
        for s0 in range(0, len(rows) - WIN + 1, STEP):
            positions.append(rows[s0:s0 + WIN])
    return np.asarray(positions)


def windows(signals, positions):
    return signals[positions].astype(np.float32)


# -------------------------------------------------------- extra features
def _nan_corr(a, b):
    am = a - np.nanmean(a, axis=1, keepdims=True)
    bm = b - np.nanmean(b, axis=1, keepdims=True)
    num = np.nansum(am * bm, axis=1)
    den = np.sqrt(np.nansum(am ** 2, axis=1) * np.nansum(bm ** 2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def extra_features(X, G):
    """X: raw windows (n, T, 24); G: the same windows of the 0.3-Hz low-pass (gravity) signal."""
    n, T, _ = X.shape
    freqs = np.fft.rfftfreq(T, d=1 / FS)
    taper = np.hanning(T)
    f = {}
    mag = {}
    with np.errstate(invalid="ignore", divide="ignore"), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        for s in SENSORS:
            acc, grav, gyro = X[:, :, ACC[s]], G[:, :, ACC[s]], X[:, :, GYRO[s]]
            body = acc - grav
            gm = np.nanmean(grav, axis=1)
            f[f"{s}_grav_pitch"] = np.degrees(np.arctan2(gm[:, 0], np.sqrt(gm[:, 1] ** 2 + gm[:, 2] ** 2)))
            f[f"{s}_grav_roll"] = np.degrees(np.arctan2(gm[:, 1], gm[:, 2]))
            bmag = np.linalg.norm(body, axis=2)
            f[f"{s}_body_mag_mean"] = np.nanmean(bmag, axis=1)
            f[f"{s}_body_mag_std"] = np.nanstd(bmag, axis=1)
            for j, ax in enumerate("xyz"):
                f[f"{s}_body_{ax}_std"] = np.nanstd(body[:, :, j], axis=1)
            amag = np.linalg.norm(acc, axis=2)
            mag[s] = amag
            f[f"{s}_jerk"] = np.nanmean(np.abs(np.diff(amag, axis=1)), axis=1) * FS
            for (i, a), (j, b) in [((0, "x"), (1, "y")), ((0, "x"), (2, "z")), ((1, "y"), (2, "z"))]:
                f[f"{s}_corr_{a}{b}"] = _nan_corr(acc[:, :, i], acc[:, :, j])
            centred = amag - np.nanmean(amag, axis=1, keepdims=True)
            P = np.abs(np.fft.rfft(centred * taper, axis=1)) ** 2
            band = (freqs >= 0.5) & (freqs <= 15)
            Pb = P[:, band]
            f[f"{s}_dominant_freq"] = freqs[band][np.argmax(np.nan_to_num(Pb, nan=-1), axis=1)]
            p = Pb / Pb.sum(axis=1, keepdims=True)
            f[f"{s}_spectral_entropy"] = -np.nansum(p * np.log(p + 1e-12), axis=1) / np.log(band.sum())
            f[f"{s}_rotation_angle"] = np.linalg.norm(np.nansum(gyro, axis=1) / FS, axis=1)
        for a, b in [("back", "ankleL"), ("back", "ankleR"), ("ankleL", "ankleR")]:
            f[f"corr_mag_{a}_{b}"] = _nan_corr(mag[a], mag[b])
    out = pd.DataFrame(f)
    # As in notebook 02: a sensor's features are missing if more than half of its samples are missing
    for s in SENSORS:
        missing = np.isnan(X[:, :, ACC[s][0]]).mean(axis=1) > 0.5
        out.loc[missing, [c for c in out.columns if c.startswith(f"{s}_")]] = np.nan
    return out


def build_feature_sets():
    """Base features on raw and 15-Hz low-pass signals, plus extra features. Rows align with the feature table."""
    fog_star = load_sensor_data()
    pos = window_positions(fog_star)
    raw = fog_star[SIGNAL_COLUMNS].to_numpy(dtype=float)
    lp15 = filtered_signals(fog_star, "low", 15)
    acc_cols = sorted(sum(ACC.values(), []))
    grav = filtered_signals(fog_star, "low", 0.3, order=2, columns=acc_cols)
    Xr, Xl, Xg = windows(raw, pos), windows(lp15, pos), windows(grav, pos)
    base_raw = extract_features(to_sensor_dict(Xr))
    base_lp = extract_features(to_sensor_dict(Xl))
    extra = extra_features(Xr, Xg)
    return base_raw, base_lp, extra


# ------------------------------------------------------------ heartbeat
def standing_spectrum(fog_star=None, min_seconds=10, sensor="back"):
    """Welch spectrum of the acceleration magnitude in continuous standing bouts without FoG."""
    fog_star = load_sensor_data() if fog_star is None else fog_star
    a = np.linalg.norm(fog_star[[f"{sensor}_acc_{x}" for x in "xyz"]].to_numpy(dtype=float), axis=1)
    standing = (fog_star["activity"].to_numpy() == 3) & (fog_star["fog"].to_numpy() == 0)
    bout = np.cumsum(np.r_[1, np.diff(standing.astype(int)) != 0]) + fog_star["recording"].to_numpy() * 10 ** 6
    spectra, n_bouts = [], 0
    for _, idx in pd.Series(np.arange(len(a))).groupby(bout):
        idx = idx.to_numpy()
        if not standing[idx[0]] or len(idx) < min_seconds * FS or np.isnan(a[idx]).any():
            continue
        fr, p = welch(a[idx] - a[idx].mean(), fs=FS, nperseg=8 * FS)
        spectra.append(p)
        n_bouts += 1
    return fr, np.array(spectra), n_bouts


# ------------------------------------------------------- feature selection
def nested_selection_cv(T, cols, fold_of, ks, seed=0, mapping=None):
    """For each fold: rank ``cols`` by the importance of an RF fitted on the training
    participants, keep the top k, refit and predict the test participants."""
    pool = ((T["purity"] >= 0.7) & T["activity_name"].isin(S.ACTIVITIES)).to_numpy()
    idx = np.flatnonzero(pool)
    y = S.map_labels(T["activity_name"], mapping)
    preds = {k: np.empty(len(T), dtype=object) for k in ks}
    ranks = []
    for f in np.unique(fold_of):
        tr, te = idx[fold_of[idx] != f], idx[fold_of[idx] == f]
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", min_samples_leaf=2, n_jobs=-1,
                                    random_state=seed).fit(T.iloc[tr][cols], y[tr])
        order = np.array(cols)[np.argsort(rf.feature_importances_)[::-1]]
        ranks.append(pd.Series(np.arange(len(cols)), index=order))
        for k in ks:
            keep = list(order[:k])
            m = RandomForestClassifier(n_estimators=100, class_weight="balanced", min_samples_leaf=2, n_jobs=-1,
                                       random_state=seed).fit(T.iloc[tr][keep], y[tr])
            preds[k][te] = m.predict(T.iloc[te][keep])
    scores = {k: f1_score(y[idx], preds[k][idx], labels=S.classes_of(mapping), average="macro", zero_division=0)
              for k in ks}
    mean_rank = pd.concat(ranks, axis=1).mean(axis=1).sort_values()
    return scores, preds, mean_rank
