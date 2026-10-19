"""FoG-STAR window features shared by notebooks 02 and 05.

Input format: raw[sensor][kind] is an array of shape
(n_windows, n_samples, 3), with axes ordered x, y, z. Kinds are
'acc' and 'gyro'. Labels and participant IDs are kept separately.
"""

import warnings

import numpy as np
import pandas as pd


SENSORS = ("ankleL", "ankleR", "back", "wrist")


def extract_features(raw, fs=60, sensors=SENSORS):
    """Return notebook 02's features, with one row per input window.

    This function does not augment, impute, scale, or split data. It can
    therefore be used for original windows or augmented training copies.
    A sensor's features are set to NaN when more than half of its
    acceleration-x samples are missing, matching notebook 02.
    """
    sensors = tuple(sensors)
    if not sensors:
        raise ValueError("Provide at least one sensor.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive finite sampling rate.")

    signals = {}
    expected_shape = None
    for sensor in sensors:
        signals[sensor] = {}
        for kind in ("acc", "gyro"):
            values = np.asarray(raw[sensor][kind], dtype=float)
            if values.ndim != 3 or values.shape[2] != 3 or values.shape[1] < 1:
                raise ValueError(
                    f"{sensor}/{kind} must have shape (n_windows, n_samples, 3)."
                )
            if expected_shape is None:
                expected_shape = values.shape
            if values.shape != expected_shape:
                raise ValueError("All signals must have the same shape.")
            signals[sensor][kind] = values

    n_samples = expected_shape[1]
    freqs = np.fft.rfftfreq(n_samples, d=1 / fs)
    taper = np.hanning(n_samples)
    features = {}

    def magnitude(sensor, kind):
        values = signals[sensor][kind]
        return np.sqrt(
            values[:, :, 0] ** 2
            + values[:, :, 1] ** 2
            + values[:, :, 2] ** 2
        )

    def band_power(values, low, high):
        centred = values - np.nanmean(values, axis=1, keepdims=True)
        spectrum = np.abs(np.fft.rfft(centred * taper, axis=1)) ** 2
        return spectrum[:, (freqs >= low) & (freqs < high)].sum(axis=1)

    # Missing windows yield NaNs by design. Suppress only the associated
    # reduction warnings, without changing the notebook's calculations.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)

        # Preserve notebook 02's feature names and insertion order.
        for sensor in sensors:
            for kind in ("acc", "gyro"):
                for axis_number, axis in enumerate(("x", "y", "z")):
                    values = signals[sensor][kind][:, :, axis_number]
                    name = f"{sensor}_{kind}_{axis}"
                    features[f"{name}_mean"] = np.nanmean(values, axis=1)
                    features[f"{name}_std"] = np.nanstd(values, axis=1)
                    features[f"{name}_range"] = (
                        np.nanmax(values, axis=1) - np.nanmin(values, axis=1)
                    )

        for sensor in sensors:
            for kind in ("acc", "gyro"):
                values = magnitude(sensor, kind)
                features[f"{sensor}_{kind}_mag_mean"] = np.nanmean(values, axis=1)
                features[f"{sensor}_{kind}_mag_std"] = np.nanstd(values, axis=1)

        for sensor in ("ankleL", "ankleR", "back"):
            if sensor not in signals:
                continue
            values = magnitude(sensor, "acc")
            locomotion = band_power(values, 0.5, 3)
            freeze = band_power(values, 3, 8)
            features[f"{sensor}_locomotion_power"] = locomotion
            features[f"{sensor}_freeze_power"] = freeze
            features[f"{sensor}_freeze_index"] = freeze / (locomotion + 1e-6)

    result = pd.DataFrame(features)
    for sensor in sensors:
        missing = np.isnan(signals[sensor]["acc"][:, :, 0]).mean(axis=1)
        columns = [c for c in result.columns if c.startswith(f"{sensor}_")]
        result.loc[missing > 0.5, columns] = np.nan

    return result
