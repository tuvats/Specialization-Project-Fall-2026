import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GroupKFold

# Window-local preprocessing is called inside fit/predict, so its cost is included in CNN timing.
def normalize_windows(windows):
    """Interpolate within windows, then normalize each channel."""
    # Copy to avoid modifying the original raw array during interpolation.
    windows = np.array(windows, dtype=np.float32, copy=True)
    sample_positions = np.arange(windows.shape[1])

    for window in windows:
        for channel in range(window.shape[1]):
            values = window[:, channel]
            valid = np.isfinite(values)

            if valid.all():
                continue

            if not valid.any():
                # Entire channel unavailable in this window.
                values[:] = 0.0
            else:
                # Linear interpolation; endpoint gaps use nearest valid value.
                values[:] = np.interp(
                    sample_positions,
                    sample_positions[valid],
                    values[valid],
                )

    # axis=1 is time; keepdims allows broadcasting back over the 120 samples.
    mean = windows.mean(axis=1, keepdims=True)
    std = windows.std(axis=1, keepdims=True)
    # Constant or nearly constant channels must not cause division by zero.
    normalized = (windows - mean) / np.maximum(std, 1e-6)

    assert np.isfinite(normalized).all()
    return normalized


# Estimator definitions come before the registry so every fold can clone a fresh model.
class RawWindowCNN(ClassifierMixin, BaseEstimator):
    """Keras CNN with participant-held-out epoch selection and raw preprocessing."""

    def __init__(self, filters=16, kernel_size=17, dense_units=10,
                 dropout=0.3, learning_rate=0.001, batch_size=512,
                 max_epochs=100, patience=10, random_state=0, verbose=0):
        self.filters = filters
        self.kernel_size = kernel_size
        self.dense_units = dense_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose

    @staticmethod
    def sample_weights(y, groups):
        # Equalize participant totals first, then class totals within each participant.
        weights = np.zeros(len(y), dtype=np.float32)
        for participant in np.unique(groups):
            participant_mask = groups == participant
            classes = np.unique(y[participant_mask])
            for label in classes:
                mask = participant_mask & (y == label)
                weights[mask] = 1.0 / (len(classes) * mask.sum())
        return weights / weights.mean()

    def _build(self, shape):
        import tensorflow as tf
        # Release Keras layer bookkeeping before building an independent network.
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_state)
        model = tf.keras.Sequential([
            tf.keras.Input(shape=shape),
            tf.keras.layers.Conv1D(self.filters, self.kernel_size, activation="relu"),
            tf.keras.layers.Dropout(self.dropout),
            tf.keras.layers.Conv1D(self.filters, self.kernel_size, activation="relu"),
            tf.keras.layers.Dropout(self.dropout),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            # Convert learned temporal feature maps into a vector for the dense layers.
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(self.dense_units, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(self.learning_rate),
                      loss="binary_crossentropy")
        return model

    def fit(self, X, y, groups=None):
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError("CNN requires TensorFlow. Install it in this notebook's environment and restart the kernel.") from exc
        X = normalize_windows(X)
        y = np.asarray(y, dtype=np.int32)
        if groups is None:
            raise ValueError("CNN training requires participant groups.")
        groups = np.asarray(groups)
        inner = GroupKFold(n_splits=min(4, len(np.unique(groups))))
        # Both classes must be present in the inner training and validation subsets.
        candidates = [(tr, va) for tr, va in inner.split(X, y, groups)
                      if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2]
        if not candidates:
            raise ValueError("No inner participant split contains both classes in training and validation.")
        # Use one deterministic eligible inner split, not all inner folds.
        train, valid = candidates[0]
        assert not set(groups[train]) & set(groups[valid])
        self.validation_participants_ = np.unique(groups[valid])
        selection_model = self._build(X.shape[1:])
        history = selection_model.fit(
            X[train], y[train],
            sample_weight=self.sample_weights(y[train], groups[train]),
            validation_data=(X[valid], y[valid],
                             self.sample_weights(y[valid], groups[valid])),
            epochs=self.max_epochs, batch_size=self.batch_size,
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.patience)],
            verbose=self.verbose,
        )
        # History indices start at zero, while a training epoch count starts at one.
        self.best_epoch_ = int(np.argmin(history.history["val_loss"]) + 1)
        self.selection_history_ = history.history
        # Discard selection weights; refitting starts from a new initialization.
        del selection_model
        self.model_ = self._build(X.shape[1:])
        self.model_.fit(X, y, sample_weight=self.sample_weights(y, groups),
                        epochs=self.best_epoch_, batch_size=self.batch_size,
                        verbose=self.verbose)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = normalize_windows(X)
        # Direct eager inference avoids the overhead of Keras predict() per window.
        chunks = [self.model_(X[start:start + self.batch_size], training=False).numpy().ravel()
                  for start in range(0, len(X), self.batch_size)]
        probability = np.concatenate(chunks)
        # Match sklearn probability ordering: non-FoG first, FoG second.
        return np.column_stack([1 - probability, probability])

class BayesianRawWindowCNN(RawWindowCNN):
    """Gaussian-process Bayesian search using outer-training participants only."""

    def __init__(self, max_trials=12, initial_points=5, max_epochs=100,
                 patience=10, batch_size=512, random_state=0, verbose=0):
        super().__init__(max_epochs=max_epochs, patience=patience,
                         batch_size=batch_size, random_state=random_state,
                         verbose=verbose)
        self.max_trials = max_trials
        self.initial_points = initial_points

    def fit(self, X, y, groups=None):
        import tempfile
        try:
            import tensorflow as tf
            import keras_tuner as kt
        except ImportError as exc:
            raise ImportError("Bayesian CNN requires tensorflow and keras-tuner. Install both in the notebook environment and restart the kernel.") from exc
        if self.max_trials <= self.initial_points or self.initial_points < 1:
            raise ValueError("Use 1 <= initial_points < max_trials to include Bayesian trials.")
        X = normalize_windows(X)
        y = np.asarray(y, dtype=np.int32)
        if groups is None:
            raise ValueError("Bayesian CNN training requires participant groups.")
        groups = np.asarray(groups)
        if len(np.unique(groups)) < 2:
            raise ValueError("At least two training participants are required.")
        inner = GroupKFold(n_splits=min(4, len(np.unique(groups))))
        # Both classes must be present in the inner training and validation subsets.
        candidates = [(tr, va) for tr, va in inner.split(X, y, groups)
                      if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2]
        if not candidates:
            raise ValueError("No inner participant split contains both classes in training and validation.")
        # Use one deterministic eligible inner split, not all inner folds.
        train, valid = candidates[0]
        assert not set(groups[train]) & set(groups[valid])
        self.validation_participants_ = np.unique(groups[valid])

        # The tuner varies only these five settings; each call creates a fresh CNN.
        def build_trial(hp):
            candidate = RawWindowCNN(
                filters=hp.Choice("filters", [8, 16, 32]),
                kernel_size=hp.Choice("kernel_size", [5, 9, 17]),
                dense_units=hp.Choice("dense_units", [10, 20, 40]),
                dropout=hp.Float("dropout", 0.1, 0.5, step=0.1),
                learning_rate=hp.Float("learning_rate", 1e-4, 3e-3, sampling="log"),
                random_state=self.random_state,
            )
            return candidate._build(X.shape[1:])

        # A fresh temporary directory for each fit prevents reuse across outer folds.
        with tempfile.TemporaryDirectory(prefix="fog_cnn_bayes_") as directory:
            tuner = kt.BayesianOptimization(
                build_trial, objective=kt.Objective("val_loss", direction="min"),
                max_trials=self.max_trials, num_initial_points=self.initial_points,
                seed=self.random_state, directory=directory,
                project_name="inner_training_only", overwrite=True,
            )
            # Only inner training/validation arrays are visible to the optimizer.
            tuner.search(
                X[train], y[train],
                sample_weight=self.sample_weights(y[train], groups[train]),
                validation_data=(X[valid], y[valid],
                                 self.sample_weights(y[valid], groups[valid])),
                epochs=self.max_epochs, batch_size=self.batch_size,
                callbacks=[tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=self.patience)],
                verbose=self.verbose,
            )
            # Retrieve the winning validation score and its epoch before deleting checkpoints.
            best_trial = tuner.oracle.get_best_trials(num_trials=1)[0]
            if best_trial.status != "COMPLETED" or best_trial.score is None:
                raise RuntimeError("Bayesian search did not complete a valid trial.")
            self.best_params_ = dict(best_trial.hyperparameters.values)
            self.best_epoch_ = int(best_trial.best_step) + 1
            self.best_validation_loss_ = float(best_trial.score)
            # Keep lightweight trial records for the comparison report.
            self.tuning_results_ = pd.DataFrame([
                {"trial": trial.trial_id, "status": trial.status,
                 "validation_loss": trial.score,
                 "best_epoch": int(trial.best_step) + 1 if trial.score is not None else np.nan,
                 **trial.hyperparameters.values}
                for trial in tuner.oracle.trials.values()
            ])
            del tuner

        # Refit the selected architecture on every outer-training participant.
        candidate = RawWindowCNN(**self.best_params_, random_state=self.random_state)
        self.model_ = candidate._build(X.shape[1:])
        self.model_.fit(X, y, sample_weight=self.sample_weights(y, groups),
                        epochs=self.best_epoch_, batch_size=self.batch_size,
                        verbose=self.verbose)
        self.classes_ = np.array([0, 1])
        return self