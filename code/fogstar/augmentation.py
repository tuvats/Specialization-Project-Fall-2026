"""Label-preserving augmentations for raw FoG-STAR windows.

Every function takes an array of shape (n_windows, n_samples, 24) with the
channel order of ``data.SIGNAL_COLUMNS`` (per sensor: acc xyz, gyro xyz) and
returns a new array; the input is never modified. Missing samples (NaN) stay
missing. Functions follow Um et al. (2017). ``rotation`` and ``jitter``
reproduce ``DA_Rotation`` / ``DA_Jitter`` from notebook 05 for the array layout.

Use augmentations on TRAINING windows only.
"""

import numpy as np
from scipy.interpolate import CubicSpline

try:
    from transforms3d.axangles import axangle2mat
except ImportError:  # small fallback (Rodrigues' formula)
    def axangle2mat(axis, angle):
        x, y, z = axis / np.linalg.norm(axis)
        c, s, C = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
        return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                         [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                         [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])

N_SENSORS = 4
ACC = [s * 6 + a for s in range(N_SENSORS) for a in range(3)]
GYRO = [s * 6 + 3 + a for s in range(N_SENSORS) for a in range(3)]


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def rotation(X, max_angle_deg=5, seed=0):
    """Random small rotation per window and sensor, same matrix for acc and gyro."""
    rng = _rng(seed)
    out = np.array(X, dtype=np.float32, copy=True)
    for i in range(len(X)):
        for s in range(N_SENSORS):
            axis = rng.normal(size=3)
            angle = rng.uniform(-1, 1) * np.deg2rad(max_angle_deg)
            R = axangle2mat(axis / np.linalg.norm(axis), angle)
            for start in (s * 6, s * 6 + 3):
                out[i, :, start:start + 3] = X[i, :, start:start + 3] @ R
    return out


def jitter(X, sigma_acc=0.05, sigma_gyro=0.01, seed=0):
    """Additive Gaussian noise; sigma in signal units (g and deg/s)."""
    rng = _rng(seed)
    sigma = np.zeros(X.shape[2], dtype=np.float32)
    sigma[ACC], sigma[GYRO] = sigma_acc, sigma_gyro
    return (X + rng.normal(size=X.shape).astype(np.float32) * sigma).astype(np.float32)


def scaling(X, sigma=0.1, seed=0):
    """Multiply each sensor (acc and gyro jointly) by a factor ~ N(1, sigma)."""
    rng = _rng(seed)
    factor = rng.normal(1.0, sigma, size=(len(X), 1, N_SENSORS))
    return (X * np.repeat(factor, 6, axis=2)).astype(np.float32)


def _smooth_curves(rng, n, T, sigma, knots):
    """Smooth random curves around 1, shape (n, T)."""
    xk = np.linspace(0, T - 1, knots + 2)
    yk = rng.normal(1.0, sigma, size=(n, knots + 2))
    t = np.arange(T)
    return np.stack([CubicSpline(xk, y)(t) for y in yk])


def magnitude_warp(X, sigma=0.2, knots=4, seed=0):
    """Multiply each sensor by a smooth random curve (same curve for its 6 channels)."""
    rng = _rng(seed)
    n, T, _ = X.shape
    curves = _smooth_curves(rng, n * N_SENSORS, T, sigma, knots).reshape(n, N_SENSORS, T)
    return (X * np.repeat(curves.transpose(0, 2, 1), 6, axis=2)).astype(np.float32)


def time_warp(X, sigma=0.05, knots=4, seed=0):
    """Smoothly speed up / slow down time (same distortion for all channels of a window).

    With sigma=0.05 the local speed stays within about +-10 %, so the 3-8 Hz
    freeze band is shifted by at most a few tenths of a Hz.
    """
    rng = _rng(seed)
    n, T, C = X.shape
    speed = np.clip(_smooth_curves(rng, n, T, sigma, knots), 0.5, 1.5)
    out = np.empty_like(X, dtype=np.float32)
    t = np.arange(T, dtype=float)
    for i in range(n):
        warped = np.cumsum(speed[i])
        warped = (warped - warped[0]) / (warped[-1] - warped[0]) * (T - 1)
        for c in range(C):
            v = X[i, :, c]
            ok = np.isfinite(v)
            if ok.sum() < 2:
                out[i, :, c] = v
                continue
            out[i, :, c] = np.interp(warped, t[ok], v[ok])
            out[i, ~ok, c] = np.nan  # keep missing samples missing
    return out


def permutation(X, n_segments=4, seed=0):
    """Split each window into segments and shuffle them (destroys long-range order)."""
    rng = _rng(seed)
    n, T, _ = X.shape
    edges = np.linspace(0, T, n_segments + 1).astype(int)
    out = np.empty_like(X, dtype=np.float32)
    for i in range(n):
        order = rng.permutation(n_segments)
        out[i] = np.concatenate([X[i, edges[k]:edges[k + 1]] for k in order])
    return out


AUGMENTATIONS = {
    "rotation": rotation, "jitter": jitter, "scaling": scaling,
    "magnitude_warp": magnitude_warp, "time_warp": time_warp, "permutation": permutation,
}
