"""
Uniform Temporal Resampler.
Converts irregularly timestamped webcam RGB samples onto an evenly spaced
time grid (default 30.0 Hz) required by digital filters and spectral analysis.
"""

from typing import Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator


def resample_rgb_series(
    timestamps: Sequence[float],
    rgb_values: Sequence[np.ndarray],
    target_fs: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpolates a sequence of (timestamp, [R, G, B]) samples onto a uniform grid.

    Args:
        timestamps: Monotonic timestamps in seconds.
        rgb_values: Sequence of shape-(3,) RGB arrays corresponding to timestamps.
        target_fs: Desired uniform sampling rate in Hz.

    Returns:
        Tuple of (uniform_timestamps, uniform_rgb) where uniform_rgb has shape (N, 3).
        Returns empty arrays if fewer than 2 unique samples exist.
    """
    if not np.isfinite(target_fs) or target_fs <= 0:
        raise ValueError("target_fs must be finite and positive")
    if len(timestamps) != len(rgb_values):
        raise ValueError("Timestamp and RGB lengths differ")
    if len(timestamps) < 2:
        return np.array([], dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    t_arr = np.asarray(timestamps, dtype=np.float64)
    rgb_arr = np.asarray(rgb_values, dtype=np.float64)
    if t_arr.ndim != 1 or rgb_arr.shape != (len(t_arr), 3) or not np.all(np.isfinite(t_arr)) or not np.all(np.isfinite(rgb_arr)):
        raise ValueError("Expected finite timestamps and Nx3 RGB")

    # Deduplicate any identical timestamps while preserving chronological order
    unique_t, unique_idx = np.unique(t_arr, return_index=True)
    unique_rgb = rgb_arr[unique_idx]

    if unique_t.shape[0] < 2:
        return np.array([], dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    duration = unique_t[-1] - unique_t[0]
    if duration <= 0.0:
        return np.array([], dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    num_samples = int(np.floor(duration * target_fs + 1e-9)) + 1
    if num_samples < 2:
        return np.array([], dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    uniform_t = unique_t[0] + np.arange(num_samples, dtype=np.float64) / target_fs
    uniform_t = np.minimum(uniform_t, unique_t[-1])
    uniform_rgb = np.empty((num_samples, 3), dtype=np.float64)

    if len(unique_t) >= 4:
        uniform_rgb = PchipInterpolator(unique_t, unique_rgb, axis=0, extrapolate=False)(uniform_t)
    else:
        for ch in range(3):
            uniform_rgb[:, ch] = np.interp(uniform_t, unique_t, unique_rgb[:, ch])

    return uniform_t, uniform_rgb


def resample_scalar_series(
    timestamps: Sequence[float],
    values: Sequence[float],
    target_fs: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolates a 1D (timestamp, scalar) stream onto a uniform target_fs grid."""
    if not np.isfinite(target_fs) or target_fs <= 0:
        raise ValueError("target_fs must be finite and positive")
    if len(timestamps) != len(values):
        raise ValueError("Timestamp and value lengths differ")
    if len(timestamps) < 2:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    t_arr = np.asarray(timestamps, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if (
        t_arr.ndim != 1
        or v_arr.shape[0] != t_arr.shape[0]
        or not np.all(np.isfinite(t_arr))
        or not np.all(np.isfinite(v_arr))
    ):
        raise ValueError("Expected finite timestamps and 1D values")

    unique_t, unique_idx = np.unique(t_arr, return_index=True)
    unique_v = v_arr[unique_idx]
    if unique_t.shape[0] < 2:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    duration = unique_t[-1] - unique_t[0]
    if duration <= 0.0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    num_samples = int(np.floor(duration * target_fs + 1e-9)) + 1
    if num_samples < 2:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    uniform_t = unique_t[0] + np.arange(num_samples, dtype=np.float64) / target_fs
    uniform_t = np.minimum(uniform_t, unique_t[-1])

    if len(unique_t) >= 4:
        uniform_v = PchipInterpolator(unique_t, unique_v, extrapolate=False)(uniform_t)
    else:
        uniform_v = np.interp(uniform_t, unique_t, unique_v)

    return uniform_t, np.asarray(uniform_v, dtype=np.float64)
