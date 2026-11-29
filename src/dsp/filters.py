"""
Digital Signal Conditioning & Zero-Phase Bandpass Filters.
Removes baseline drift and out-of-band noise with zero net interior phase.
Edge transients and waveform distortion still limit optical peak timing.
"""

from typing import Tuple

import numpy as np
from scipy.signal import butter, detrend, filtfilt


def bandpass_filter(
    signal: np.ndarray,
    fs: float = 30.0,
    low_hz: float = 0.70,
    high_hz: float = 3.00,
    order: int = 4,
    normalize: bool = True,
) -> np.ndarray:
    """
    Applies linear detrending followed by a zero-phase Butterworth bandpass filter.

    Args:
        signal: 1D input time-series signal.
        fs: Sampling frequency in Hz.
        low_hz: Lower cutoff frequency in Hz (0.70 Hz = 42 BPM).
        high_hz: Upper cutoff frequency in Hz (3.00 Hz = 180 BPM).
        order: Butterworth filter order.
        normalize: If True, standardizes output to zero mean and unit variance.

    Returns:
        Filtered 1D numpy array of the same length as input.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError("Expected a finite one-dimensional signal")
    if not np.isfinite(fs) or not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("Filter cutoffs must lie strictly inside Nyquist")
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("Filter order must be a positive integer")
    n = arr.shape[0]
    if n < 36:
        # Too short for stable zero-phase padding; return detrended signal
        return detrend(arr) if n >= 2 else arr.copy()

    nyquist = 0.5 * fs
    low_norm = max(low_hz / nyquist, 1e-4)
    high_norm = min(high_hz / nyquist, 0.99)

    if low_norm >= high_norm:
        raise ValueError(f"Invalid frequency band: low_hz={low_hz}, high_hz={high_hz} at fs={fs}")

    detrended = detrend(arr, type="linear")
    b, a = butter(order, [low_norm, high_norm], btype="bandpass")

    padlen = min(3 * max(len(a), len(b)), n - 1)
    filtered = filtfilt(b, a, detrended, padlen=padlen)

    if normalize:
        std = np.std(filtered)
        if std > 1e-8:
            filtered = (filtered - np.mean(filtered)) / std
        else:
            filtered = np.zeros_like(filtered)

    return filtered


def condition_pulse_signal(
    raw_bvp: np.ndarray,
    fs: float = 30.0,
    hr_band_hz: Tuple[float, float] = (0.70, 3.00),
) -> np.ndarray:
    """
    Full conditioning pipeline for cardiac pulse wave extraction:
    Detrend -> Zero-Phase Bandpass (42-180 BPM) -> Z-Score Normalization.
    """
    return bandpass_filter(
        signal=raw_bvp,
        fs=fs,
        low_hz=hr_band_hz[0],
        high_hz=hr_band_hz[1],
        order=4,
        normalize=True,
    )
