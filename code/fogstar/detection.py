"""FoG detection: metrics, feature models, CV loop and a configurable 1D CNN.

``detection_metrics``, ``fog_probability``, ``sample_weights`` and the
window normalization come from notebook 05; ``CNNDetector``
generalizes its ``RawWindowCNN`` so that training, normalization, architecture,
input channels, hybrid features and augmentation can be ablated one at a time.
"""

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import RESULTS_DIR, SIGNAL_COLUMNS, channel_index, detection_dataset

THRESHOLD = 0.5


# ----------------------------------------------------------------- metrics
def detection_metrics(truth, probability, threshold=THRESHOLD):
    truth = np.asarray(truth)
    probability = np.asarray(probability)
    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    both = len(np.unique(truth)) == 2
    return {
        "ROC_AUC": roc_auc_score(truth, probability) if both else np.nan,
        "average_precision": average_precision_score(truth, probability) if both else np.nan,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "precision": precision_score(truth, pred, zero_division=0),
        "F1": f1_score(truth, pred, zero_division=0) if tp + fn else np.nan,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }

# Define a function to calculate the ROC-AUC for each held-out participant fold.
def auc_by_fold(truth, probabilities, splits):
    """Calculate ROC-AUC on each held-out participant fold."""
    return [
        roc_auc_score(truth[test], probabilities[test])
        for _, test in splits
    ]

# Calculate sensitivity at a given specificity level using the ROC curve.
# Sensitivity: The proportion of actual FoG windows correctly identified.
# Specificity: The proportion of non-FoG windows correctly identified.
def sens_at_spec(truth, p, spec=0.90):
    fpr, tpr, _ = roc_curve(truth, p)
    return tpr[np.searchsorted(fpr, 1 - spec, side="right") - 1]


# Collect the evaluation metrics for each model's predictions, 
# including AUC, average precision, F1 score, sensitivity, specificity, and fold-wise AUC statistics.
def summarize_predictions(name, truth, p, splits, seed=0):
    m = detection_metrics(truth, p)
    folds = auc_by_fold(truth, p, splits)
    return {"model": name, "seed": seed, "AUC": m["ROC_AUC"], "AP": m["average_precision"],
            "F1@0.5": m["F1"], "sens@0.5": m["sensitivity"], "spec@0.5": m["specificity"],
            "sens@spec0.90": sens_at_spec(truth, p), "fold_mean_AUC": np.mean(folds), "fold_std_AUC": np.std(folds)}


def fog_probability(fitted, X):
    positive = int(np.flatnonzero(np.asarray(fitted.classes_) == 1)[0])
    values = np.asarray(fitted.predict_proba(X))[:, positive]
    assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
    return values


def threshold_for_sensitivity(truth, probability, target=0.8):
    """Largest threshold whose sensitivity on (truth, probability) is >= target."""
    fpr, tpr, thr = roc_curve(truth, probability)
    ok = np.flatnonzero(tpr >= target)
    return float(min(thr[ok[0]], 1.0))


# ----------------------------------------------------------- feature models
def make_rf(random_state=0):
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  min_samples_leaf=5, n_jobs=-1, random_state=random_state)


def make_svm(random_state=0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                             probability=True, random_state=random_state))


# ------------------------------------------------------------------ CV loop
def run_cv(estimator, X, y, groups, splits, fit_groups=False, inner_threshold=False,
           verbose=False):
    """Out-of-fold FoG probabilities for ``splits``.

    ``X`` may be a DataFrame (feature models) or array (CNN). With
    ``inner_threshold`` the 80 %-sensitivity threshold is chosen per fold on
    out-of-fold predictions of the TRAINING participants (nested GroupKFold(4)),
    as in notebook S1; this costs 4 extra fits per fold.
    Returns (probability, per-row threshold, per-fold DataFrame).
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    take = (lambda A, i: A.iloc[i]) if hasattr(X, "iloc") else (lambda A, i: A[i])
    probability = np.full(len(y), np.nan)
    thresholds = np.full(len(y), THRESHOLD)
    rows = []
    for fold, (train, test) in enumerate(splits, start=1):
        start = time.perf_counter()
        model = clone(estimator)
        kw = {"groups": groups[train]} if fit_groups else {}
        model.fit(take(X, train), y[train], **kw)
        probability[test] = fog_probability(model, take(X, test))
        if inner_threshold:
            inner_p = np.full(len(train), np.nan)
            for itr, ite in GroupKFold(4).split(train, y[train], groups[train]):
                m = clone(estimator)
                kw = {"groups": groups[train][itr]} if fit_groups else {}
                m.fit(take(X, train[itr]), y[train][itr], **kw)
                inner_p[ite] = fog_probability(m, take(X, train[ite]))
            thresholds[test] = threshold_for_sensitivity(y[train], inner_p)
        rows.append({"fold": fold, "seconds": time.perf_counter() - start,
                     "epochs": getattr(model, "best_epoch_", np.nan),
                     **detection_metrics(y[test], probability[test])})
        if verbose:
            print(f"  fold {fold}: AUC {rows[-1]['ROC_AUC']:.3f}, "
                  f"epochs {rows[-1]['epochs']}, {rows[-1]['seconds']:.0f} s", flush=True)
    assert np.isfinite(probability[np.concatenate([t for _, t in splits])]).all()
    return probability, thresholds, pd.DataFrame(rows)


def baseline_detection_oof(force=False):
    """Cached out-of-fold RF and SVM probabilities on the shared detection folds.

    Also serves as a regression check against notebook 05
    (pooled AUC RF 0.871, SVM 0.884).
    """
    path = RESULTS_DIR / "detection_oof_baselines.csv"
    data, features, _, splits = detection_dataset()
    if path.exists() and not force:
        out = pd.read_csv(path)
        assert len(out) == len(data)
        return out
    out = data[["recording", "subjectID", "t_start", "y"]].copy()
    for name, model in {"rf": make_rf(), "svm": make_svm()}.items():
        p, thr, _ = run_cv(model, data[features], data["y"], data["subjectID"], splits,
                           inner_threshold=True)
        out[f"p_{name}"] = p
        out[f"thr80_{name}"] = thr
    out.to_csv(path, index=False)
    return out


# ------------------------------------------------------------- CNN helpers
def sample_weights(y, groups):
    """Equal total weight per participant, split equally over its classes; mean 1."""
    weights = np.zeros(len(y), dtype=np.float32)
    for participant in np.unique(groups):
        pm = groups == participant
        classes = np.unique(y[pm])
        for label in classes:
            mask = pm & (y == label)
            weights[mask] = 1.0 / (len(classes) * mask.sum())
    return weights / weights.mean()


def interpolate_windows(windows):
    """Linear interpolation of gaps within each window/channel; empty channels -> 0."""
    windows = np.array(windows, dtype=np.float32, copy=True)
    if np.isfinite(windows).all():
        return windows
    t = np.arange(windows.shape[1])
    bad_w, bad_c = np.nonzero(~np.isfinite(windows).all(axis=1))
    for w, c in zip(bad_w, bad_c):
        v = windows[w, :, c]
        ok = np.isfinite(v)
        v[:] = np.interp(t, t[ok], v[ok]) if ok.any() else 0.0
    return windows


def add_magnitudes(windows):
    """Append acc and gyro magnitude for every sensor present (3 consecutive axes)."""
    n_triplets = windows.shape[2] // 3
    mags = [np.linalg.norm(windows[:, :, 3 * k:3 * k + 3], axis=2) for k in range(n_triplets)]
    return np.concatenate([windows, np.stack(mags, axis=2)], axis=2)


class CNNDetector(ClassifierMixin, BaseEstimator):
    """1D CNN on raw 2-s windows with participant-held-out epoch selection.

    Parameters (ablation switches)
    ------------------------------
    norm : "window"  per-window/per-channel z-score (notebook 05 baseline)
           "global"  per-channel standardization with training-set statistics
           "window+stats" per-window z-score plus each channel's window mean and
                     log-std as extra constant channels (keeps amplitude info)
    arch : "baseline" (notebook 05), "deep" (3 conv blocks, BN, GAP), "light"
    epoch_mode : "first"  epochs from the first eligible inner split (notebook 05)
                 "median" median best epoch over all inner GroupKFold(4) splits
                 "ensemble" average the inner-fold models (best weights restored)
    sensors : tuple of sensor names used as input channels
    magnitudes : append acc/gyro magnitude channels
    hybrid : X passed to fit/predict is a tuple (raw windows, feature matrix); the
             scaled hand-crafted features join the CNN embedding before the head
    augment : callable(X_raw, rng) -> X_raw applied to every training batch
    """

    def __init__(self, norm="window", arch="baseline", epoch_mode="first",
                 sensors=("ankleL", "ankleR", "back", "wrist"), kinds=("acc", "gyro"), magnitudes=False,
                 hybrid=False, augment=None, filters=16, kernel_size=17, dense_units=10,
                 dropout=0.3, learning_rate=1e-3, batch_size=512, max_epochs=100,
                 patience=10, reduce_lr=False, weight_decay=None, random_state=0, verbose=0):
        self.norm = norm
        self.arch = arch
        self.epoch_mode = epoch_mode
        self.sensors = sensors
        self.kinds = kinds
        self.weight_decay = weight_decay
        self.magnitudes = magnitudes
        self.hybrid = hybrid
        self.augment = augment
        self.filters = filters
        self.kernel_size = kernel_size
        self.dense_units = dense_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.reduce_lr = reduce_lr
        self.random_state = random_state
        self.verbose = verbose

    # ---------------------------------------------------------- preprocessing
    def _split_input(self, X):
        if self.hybrid:
            raw, feats = X
            return raw, np.asarray(feats, dtype=np.float32)
        return X, None

    def _transform(self, raw24):
        """Channel selection (+ magnitudes) of interpolated 24-channel windows."""
        cols = [i for i in channel_index(self.sensors) if SIGNAL_COLUMNS[i].split("_")[1] in self.kinds]
        raw = raw24[:, :, cols]
        return add_magnitudes(raw) if self.magnitudes else raw

    def _fit_norm(self, raw):
        if self.norm == "global":
            self.mu_ = raw.mean(axis=(0, 1), keepdims=True)
            self.sd_ = np.maximum(raw.std(axis=(0, 1), keepdims=True), 1e-6)
        elif self.norm == "window+stats":
            stats = self._window_stats(raw)
            self.mu_ = stats.mean(axis=0, keepdims=True)
            self.sd_ = np.maximum(stats.std(axis=0, keepdims=True), 1e-6)

    @staticmethod
    def _window_stats(raw):
        return np.concatenate([raw.mean(axis=1), np.log(raw.std(axis=1) + 1e-3)], axis=1)

    def _normalize(self, raw):
        if self.norm == "global":
            return ((raw - self.mu_) / self.sd_).astype(np.float32)
        if self.norm == "mean":       # Borzi et al.: remove each window's mean only (amplitude kept)
            return (raw - raw.mean(axis=1, keepdims=True)).astype(np.float32)
        z = (raw - raw.mean(axis=1, keepdims=True)) / np.maximum(raw.std(axis=1, keepdims=True), 1e-6)
        if self.norm == "window":
            return z.astype(np.float32)
        stats = (self._window_stats(raw) - self.mu_) / self.sd_
        stats = np.repeat(stats[:, None, :], raw.shape[1], axis=1)
        return np.concatenate([z, stats], axis=2).astype(np.float32)

    def _fit_features(self, feats):
        if feats is None:
            return
        self.f_med_ = np.nanmedian(feats, axis=0)
        filled = np.where(np.isnan(feats), self.f_med_, feats)
        self.f_mu_ = filled.mean(axis=0)
        self.f_sd_ = np.maximum(filled.std(axis=0), 1e-6)

    def _features(self, feats):
        filled = np.where(np.isnan(feats), self.f_med_, feats)
        return np.clip((filled - self.f_mu_) / self.f_sd_, -10, 10).astype(np.float32)

    def _inputs(self, raw24, feats):
        x = self._normalize(self._transform(raw24))
        return [x, self._features(feats)] if self.hybrid else x

    # ------------------------------------------------------------- network
    def _build(self, shape, n_features, seed):
        import tensorflow as tf
        L = tf.keras.layers
        tf.keras.utils.set_random_seed(seed)
        inp = tf.keras.Input(shape=shape)
        if self.arch == "baseline":
            h = L.Conv1D(self.filters, self.kernel_size, activation="relu")(inp)
            h = L.Dropout(self.dropout)(h)
            h = L.Conv1D(self.filters, self.kernel_size, activation="relu")(h)
            h = L.Dropout(self.dropout)(h)
            h = L.MaxPooling1D(2)(h)
            h = L.Flatten()(h)
        elif self.arch == "deep":
            h = inp
            for f, k in [(self.filters, 9), (2 * self.filters, 7), (2 * self.filters, 5)]:
                h = L.Conv1D(f, k, padding="same", use_bias=False)(h)
                h = L.BatchNormalization()(h)
                h = L.Activation("relu")(h)
                h = L.MaxPooling1D(2)(h)
                h = L.Dropout(self.dropout)(h)
            h = L.GlobalAveragePooling1D()(h)
        elif self.arch == "borzi":
            # Borzi et al. (2025, J Parkinsons Dis; github.com/Lu1g1n0): 4 causal conv layers + GAP
            reg = tf.keras.regularizers.l2(1e-3)
            conv = lambda f, k: L.Conv1D(f, k, padding="causal", activation="relu", kernel_regularizer=reg)
            h = L.Dropout(self.dropout)(conv(16, 9)(inp))
            h = L.Dropout(self.dropout)(conv(16, 7)(h))
            h = L.MaxPooling1D(4)(h)
            h = L.Dropout(self.dropout)(conv(24, 5)(h))
            h = L.MaxPooling1D(3)(h)
            h = conv(24, 5)(h)
            h = L.GlobalAveragePooling1D()(h)
        elif self.arch == "light":
            # Lightweight two-block CNN in the spirit of Borzi et al. (2025a)
            h = L.Conv1D(8, 9, padding="same", activation="relu")(inp)
            h = L.MaxPooling1D(2)(h)
            h = L.Conv1D(16, 5, padding="same", activation="relu")(h)
            h = L.GlobalAveragePooling1D()(h)
        else:
            raise ValueError(self.arch)
        inputs = [inp]
        if self.hybrid:
            f_in = tf.keras.Input(shape=(n_features,))
            inputs.append(f_in)
            f = L.Dropout(self.dropout)(L.Dense(32, activation="relu")(f_in))
            h = L.Concatenate()([h, f])
        h = L.Dense(self.dense_units, activation="relu")(h)
        if self.arch != "baseline":
            h = L.Dropout(self.dropout)(h)
        out = L.Dense(1, activation="sigmoid")(h)
        model = tf.keras.Model(inputs if self.hybrid else inp, out)
        opt = (tf.keras.optimizers.AdamW(self.learning_rate, weight_decay=self.weight_decay)
               if self.weight_decay else tf.keras.optimizers.Adam(self.learning_rate))
        model.compile(optimizer=opt, loss="binary_crossentropy")
        return model

    def _train(self, raw, feats, y, w, epochs, seed, valid=None):
        """Train one network; ``valid`` = (raw, feats, y, w) enables early stopping."""
        import tensorflow as tf
        n_feat = 0 if feats is None else feats.shape[1]
        shape = self._normalize(self._transform(raw[:2])).shape[1:]
        model = self._build(shape, n_feat, seed)
        callbacks = []
        if self.reduce_lr:
            callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if valid else "loss", factor=0.5, patience=4, min_lr=1e-5))
        kw = {}
        if valid is not None:
            vr, vf, vy, vw = valid
            kw["validation_data"] = (self._inputs(vr, vf), vy, vw)
            callbacks.append(tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.patience,
                restore_best_weights=self.epoch_mode != "first"))
        if self.augment is None:
            history = model.fit(self._inputs(raw, feats), y, sample_weight=w, epochs=epochs,
                                batch_size=self.batch_size, callbacks=callbacks,
                                verbose=self.verbose, shuffle=True, **kw)
        else:
            seq = _AugmentedBatches(self, raw, feats, y, w, seed)
            history = model.fit(seq, epochs=epochs, callbacks=callbacks,
                                verbose=self.verbose, **kw)
        return model, history.history

    # ----------------------------------------------------------------- API
    def fit(self, X, y, groups):
        raw, feats = self._split_input(X)
        raw = interpolate_windows(raw)  # augmentation acts on these 24-channel windows
        y = np.asarray(y, dtype=np.int32)
        groups = np.asarray(groups)
        self._fit_norm(self._transform(raw))
        self._fit_features(feats)
        inner = GroupKFold(n_splits=min(4, len(np.unique(groups))))
        splits = [(tr, va) for tr, va in inner.split(raw, y, groups)
                  if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2]
        if not splits:
            raise ValueError("No inner participant split has both classes in train and validation.")
        if self.epoch_mode == "first":
            splits = splits[:1]
        sub = lambda A, i: None if A is None else A[i]
        epochs, self.inner_models_ = [], []
        self.inner_histories_ = []
        for k, (tr, va) in enumerate(splits):
            model, hist = self._train(
                raw[tr], sub(feats, tr), y[tr], sample_weights(y[tr], groups[tr]),
                self.max_epochs, self.random_state + k,
                valid=(raw[va], sub(feats, va), y[va], sample_weights(y[va], groups[va])))
            epochs.append(int(np.argmin(hist["val_loss"]) + 1))
            self.inner_histories_.append(hist)
            if self.epoch_mode == "ensemble":
                self.inner_models_.append(model)
        self.inner_epochs_ = epochs
        self.best_epoch_ = int(np.median(epochs))
        if self.epoch_mode != "ensemble":
            self.model_, _ = self._train(raw, feats, y, sample_weights(y, groups),
                                         self.best_epoch_, self.random_state + 100)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        raw, feats = self._split_input(X)
        inputs = self._inputs(interpolate_windows(raw), feats)
        models = self.inner_models_ if self.epoch_mode == "ensemble" else [self.model_]
        p = np.mean([_predict(m, inputs, self.batch_size) for m in models], axis=0)
        return np.column_stack([1 - p, p])


def _predict(model, inputs, batch_size):
    n = len(inputs[0]) if isinstance(inputs, list) else len(inputs)
    chunks = []
    for s in range(0, n, batch_size):
        part = [a[s:s + batch_size] for a in inputs] if isinstance(inputs, list) else inputs[s:s + batch_size]
        chunks.append(model(part, training=False).numpy().ravel())
    return np.concatenate(chunks)


def _make_sequence_class():
    import tensorflow as tf

    class AugmentedBatches(tf.keras.utils.PyDataset):
        """Shuffled batches with a fresh random augmentation every epoch."""

        def __init__(self, det, raw, feats, y, w, seed):
            super().__init__()
            self.det, self.raw, self.feats, self.y, self.w = det, raw, feats, y, w
            self.rng = np.random.default_rng(seed)
            self.order = self.rng.permutation(len(y))

        def __len__(self):
            return int(np.ceil(len(self.y) / self.det.batch_size))

        def __getitem__(self, i):
            idx = self.order[i * self.det.batch_size:(i + 1) * self.det.batch_size]
            raw = self.det.augment(self.raw[idx], self.rng)
            feats = None if self.feats is None else self.feats[idx]
            return self.det._inputs(raw, feats), self.y[idx], self.w[idx]

        def on_epoch_end(self):
            self.order = self.rng.permutation(len(self.y))

    return AugmentedBatches


def _AugmentedBatches(*args):
    return _make_sequence_class()(*args)
