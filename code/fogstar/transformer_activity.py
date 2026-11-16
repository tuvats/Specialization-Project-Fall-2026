"""Small transformer over the sequence of preceding windows for activity classification (S12).

Each window is represented by the sequence of its own feature vector and those
of the L-1 preceding windows of the same recording (past only, so it works in
real time). Positions before the start of a recording are padded and masked.
The 97 features are imputed with the training median and standardized with
training statistics. Training mirrors the improved CNN (notebook 06): within
each outer fold, four networks are trained on inner GroupKFold(4) splits of the
training participants with early stopping on the held-out group, and their
predicted probabilities are averaged. Results are cached per variant/seed/fold.
"""

import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import severity as S
from data import RESULTS_DIR

OUT = RESULTS_DIR / "transformer"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = list(S.ACTIVITIES)
CONFIGS = {"base": dict(d=64, heads=4, ff=128, n_layers=2, dropout=0.2, lr=1e-3),
           "small": dict(d=32, heads=2, ff=64, n_layers=1, dropout=0.3, lr=3e-4)}


def sequence_index(table, L):
    """(n, L) row indices of the L most recent windows of the same recording (-1 = padding)."""
    rec = table["recording"].to_numpy()
    n = len(table)
    idx = np.full((n, L), -1, dtype=np.int64)
    for j in range(L):
        shift = L - 1 - j                     # last column = current window
        src = np.arange(n) - shift
        ok = (src >= 0)
        ok[ok] &= rec[src[ok]] == rec[np.arange(n)[ok]]
        idx[ok, j] = src[ok]
    return idx


def build(L, n_feat, seed, d=64, heads=4, ff=128, n_layers=2, dropout=0.2, lr=1e-3):
    import keras
    from keras import layers, ops

    keras.utils.set_random_seed(seed)

    class AddPosition(layers.Layer):
        def build(self, input_shape):
            self.pos = self.add_weight(shape=(input_shape[1], input_shape[2]), initializer="random_normal",
                                       trainable=True, name="pos")

        def call(self, x):
            return x + self.pos

    x_in = keras.Input((L, n_feat))
    m_in = keras.Input((L, L), dtype="bool")
    x = layers.Dense(d)(x_in)
    x = AddPosition()(x)
    for _ in range(n_layers):
        a = layers.MultiHeadAttention(num_heads=heads, key_dim=d // heads, dropout=dropout)(x, x, attention_mask=m_in)
        x = layers.LayerNormalization()(x + layers.Dropout(dropout)(a))
        f = layers.Dense(ff, activation="relu")(x)
        f = layers.Dense(d)(layers.Dropout(dropout)(f))
        x = layers.LayerNormalization()(x + layers.Dropout(dropout)(f))
    last = x[:, -1, :]
    out = layers.Dense(len(CLASSES), activation="softmax")(layers.Dropout(dropout)(last))
    model = keras.Model([x_in, m_in], out)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy")
    return model


def _inputs(F, idx):
    X = np.where(idx[..., None] >= 0, F[np.clip(idx, 0, None)], 0.0).astype(np.float32)
    valid = idx >= 0
    mask = valid[:, None, :] & valid[:, :, None]            # attend only between valid positions
    mask |= np.eye(idx.shape[1], dtype=bool)[None]         # keep padded rows defined
    return [X, mask]


def _weights(y):
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = len(y) / (len(CLASSES) * np.maximum(counts[y], 1))
    return w.astype(np.float32)


def fold_predict(T, features, fold_of, k, L, seed, cfg="base", max_epochs=60, patience=8, batch=256, verbose=0):
    """Outer fold k: probabilities (n_test, 7) for the labelled test windows, cached."""
    path = OUT / (f"L{L}__s{seed}__f{k}.pkl" if cfg == "base" else f"{cfg}__L{L}__s{seed}__f{k}.pkl")
    if path.exists():
        return pickle.loads(path.read_bytes())
    import keras
    t0 = time.perf_counter()
    pool = ((T["purity"] >= 0.7) & T["activity_name"].isin(S.ACTIVITIES)).to_numpy()
    y_all = pd.Categorical(T["activity_name"], categories=CLASSES).codes
    subj = T["subjectID"].to_numpy()
    train_all = np.flatnonzero(fold_of != k)
    F = T[features].to_numpy(dtype=float)
    med = np.nanmedian(F[train_all], axis=0)
    F = np.where(np.isnan(F), med, F)
    mu, sd = F[train_all].mean(0), F[train_all].std(0) + 1e-6
    F = (F - mu) / sd
    idx = sequence_index(T, L)
    tr = np.flatnonzero((fold_of != k) & pool)
    te = np.flatnonzero((fold_of == k) & pool)
    X_te = _inputs(F, idx[te])
    probs, epochs = [], []
    for j, (itr, iva) in enumerate(GroupKFold(4).split(tr, groups=subj[tr])):
        a, b = tr[itr], tr[iva]
        model = build(L, len(features), int(seed * 100 + 10 * k + j), **CONFIGS[cfg])
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
              keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5)]
        h = model.fit(_inputs(F, idx[a]), y_all[a], sample_weight=_weights(y_all[a]),
                      validation_data=(_inputs(F, idx[b]), y_all[b], _weights(y_all[b])),
                      epochs=max_epochs, batch_size=batch, callbacks=cb, verbose=verbose)
        epochs.append(int(np.argmin(h.history["val_loss"]) + 1))
        probs.append(model.predict(X_te, batch_size=1024, verbose=0))
        keras.backend.clear_session()
    res = {"te": te, "P": np.mean(probs, axis=0), "epochs": epochs, "seconds": time.perf_counter() - t0}
    path.write_bytes(pickle.dumps(res))
    return res


def transformer_cv(T, features, fold_of, L, seed, cfg="base", verbose=True):
    """Out-of-fold probabilities for all labelled windows (DataFrame indexed by table row)."""
    parts = []
    for k in np.unique(fold_of):
        r = fold_predict(T, features, fold_of, k, L, seed, cfg=cfg)
        parts.append(pd.DataFrame(r["P"], index=r["te"], columns=[f"pact_{c}" for c in CLASSES]))
        if verbose:
            print(f"{cfg} L={L} seed {seed} fold {k}: {r['seconds']:.0f} s, epochs {r['epochs']}", flush=True)
    return pd.concat(parts).sort_index()
