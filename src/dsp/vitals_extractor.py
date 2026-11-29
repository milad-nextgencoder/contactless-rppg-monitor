"""Investigational optical pulse rate, respiration proxies and pulse variability.
Legacy stress fields are retained for API compatibility and always disabled.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.signal import detrend

from src.dsp.filters import bandpass_filter
from src.dsp.variability import pulse_intervals, interval_metrics, respiration_fusion


@dataclass
class VitalsSnapshot:
    ready: bool
    bpm: float
    respiration_brpm: float
    rmssd_ms: float
    sdnn_ms: float
    stress_score: float         # Deprecated compatibility field; disabled
    stress_level: str           # Always NOT VALIDATED
    stress_spike: bool          # Deprecated; always False
    peak_indices: np.ndarray    # Sample indices of detected heartbeats in clean_bvp
    valid_beat_count: int
    pnn50_pct: Optional[float] = None
    lf_power_ms2: Optional[float] = None
    hf_power_ms2: Optional[float] = None
    lf_hf_ratio: Optional[float] = None
    hrv_available: bool = False
    rate_rejected: bool = False
    fft_bpm_axis: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    fft_power_norm: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))


def _parabolic_peak_freq(freqs: np.ndarray, magnitudes: np.ndarray, peak_idx: int) -> float:
    """Refines FFT peak frequency using 3-point parabolic interpolation."""
    if peak_idx <= 0 or peak_idx >= len(magnitudes) - 1:
        return float(freqs[peak_idx])

    alpha = magnitudes[peak_idx - 1]
    beta = magnitudes[peak_idx]
    gamma = magnitudes[peak_idx + 1]

    denom = alpha - 2.0 * beta + gamma
    if abs(denom) < 1e-12:
        return float(freqs[peak_idx])

    delta = 0.5 * (alpha - gamma) / denom
    delta = float(np.clip(delta, -0.5, 0.5))
    bin_width = float(freqs[1] - freqs[0])
    return float(freqs[peak_idx] + delta * bin_width)


def compute_hr_spectrum(
    clean_bvp: np.ndarray,
    fs: float = 30.0,
    hr_band_hz: Tuple[float, float] = (0.70, 3.00),
    prior_bpm: Optional[float] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Computes the normalized cardiac frequency spectrum and estimates Heart Rate (BPM)
    with 2nd-harmonic suppression and optional temporal continuity weighting.
    """
    n = clean_bvp.shape[0]
    if n < int(fs * 3.0):
        return 0.0, np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    if not np.isfinite(clean_bvp).all() or np.std(clean_bvp) < 1e-8:
        return 0.0, np.array([]), np.array([])
    windowed = detrend(clean_bvp, type="linear") * np.hanning(n)
    nfft = max(4096, 1 << int(np.ceil(np.log2(n * 8))))

    spectrum = np.abs(np.fft.rfft(windowed, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    band_mask = (freqs >= hr_band_hz[0]) & (freqs <= hr_band_hz[1])
    if not np.any(band_mask):
        return 0.0, np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    band_freqs = freqs[band_mask]
    band_mag = spectrum[band_mask]
    bpm_axis = band_freqs * 60.0

    # Gentle temporal continuity prior prevents sudden single-frame octave jumps
    weighted_mag = band_mag.copy()
    if prior_bpm is not None and 42.0 <= prior_bpm <= 180.0:
        gaussian_prior = 0.75 + 0.25 * np.exp(-0.5 * ((bpm_axis - prior_bpm) / 18.0) ** 2)
        weighted_mag = weighted_mag * gaussian_prior

    peak_idx = int(np.argmax(weighted_mag))
    peak_mag = float(band_mag[peak_idx])
    dominant_hz = float(band_freqs[peak_idx])

    # Check if dominant peak is the 2nd harmonic of a true fundamental peak at half_hz
    half_hz = dominant_hz * 0.5
    if half_hz >= hr_band_hz[0]:
        sub_mask = np.abs(band_freqs - half_hz) <= 0.08  # +/- 4.8 BPM window
        if np.any(sub_mask):
            sub_indices = np.where(sub_mask)[0]
            best_sub_idx = int(sub_indices[np.argmax(band_mag[sub_indices])])
            if float(band_mag[best_sub_idx]) >= 0.42 * peak_mag:
                peak_idx = best_sub_idx

    refined_hz = _parabolic_peak_freq(band_freqs, band_mag, peak_idx)
    bpm = float(refined_hz * 60.0)

    # Downsample spectrum to ~90 points across 42-180 BPM for smooth dashboard plotting
    power = band_mag ** 2
    max_p = float(np.max(power))
    norm_power = (power / max_p) if max_p > 1e-12 else np.zeros_like(power)

    step = max(1, len(bpm_axis) // 90)
    return bpm, bpm_axis[::step], norm_power[::step]


def estimate_heart_rate_fft(
    clean_bvp: np.ndarray,
    fs: float = 30.0,
    hr_band_hz: Tuple[float, float] = (0.70, 3.00),
) -> float:
    """Backward-compatible helper returning estimated Heart Rate in BPM."""
    bpm, _, _ = compute_hr_spectrum(clean_bvp, fs=fs, hr_band_hz=hr_band_hz)
    return bpm


def estimate_respiration_rate(
    raw_bvp: np.ndarray,
    fs: float = 30.0,
    resp_band_hz: Tuple[float, float] = (0.15, 0.40),
) -> float:
    """
    Estimates Respiration Rate in Breaths Per Minute (BrPM) from slow
    respiratory modulation in the un-highpassed raw BVP trace.
    """
    n = raw_bvp.shape[0]
    if n < int(fs * 7.0) or not np.isfinite(raw_bvp).all() or np.std(raw_bvp) < 1e-8:
        return 0.0

    resp_wave = bandpass_filter(
        signal=raw_bvp,
        fs=fs,
        low_hz=resp_band_hz[0],
        high_hz=resp_band_hz[1],
        order=3,
        normalize=True,
    )

    windowed = resp_wave * np.hanning(n)
    nfft = max(4096, 1 << int(np.ceil(np.log2(n * 8))))
    spectrum = np.abs(np.fft.rfft(windowed, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    band_mask = (freqs >= resp_band_hz[0]) & (freqs <= resp_band_hz[1])
    if not np.any(band_mask):
        return 0.0

    band_freqs = freqs[band_mask]
    band_mag = spectrum[band_mask]
    peak_idx = int(np.argmax(band_mag))

    resp_hz = _parabolic_peak_freq(band_freqs, band_mag, peak_idx)
    return float(resp_hz * 60.0)


def extract_hrv_metrics(
    clean_bvp: np.ndarray,
    fs: float = 30.0,
    expected_bpm: Optional[float] = None,
) -> Tuple[float, float, np.ndarray, int]:
    """
    Detects systolic heartbeat peaks, rejects ectopic/artifact intervals,
    and calculates time-domain HRV metrics (RMSSD and SDNN in milliseconds).
    """
    peaks, times, ibis, valid = pulse_intervals(clean_bvp, fs, expected_bpm)
    metrics = interval_metrics(ibis, times[1:], valid)
    return metrics["rmssd_ms"] or 0.0, metrics["sdnn_ms"] or 0.0, peaks, int(valid.sum())


class VitalsExtractor:
    """Stateful research estimates. Rejected rate changes never enter the prior."""

    def __init__(self, fs=30.0, hr_band_hz=(0.70, 3.00), resp_band_hz=(0.15, 0.40),
                 hrv_min_seconds=30, frequency_hrv_min_seconds=300,
                 respiration_min_seconds=30, max_hr_change_bpm_per_second=8):
        self.fs, self.hr_band_hz, self.resp_band_hz = fs, hr_band_hz, resp_band_hz
        self.hrv_min_seconds = hrv_min_seconds
        self.frequency_hrv_min_seconds = frequency_hrv_min_seconds
        self.respiration_min_seconds = respiration_min_seconds
        self.max_rate = max_hr_change_bpm_per_second
        self._bpm_smooth = None

    def reset_baseline(self):
        self._bpm_smooth = None

    def analyze(self, raw_bvp, clean_bvp, elapsed_seconds=0.5):
        bpm, axis, power = compute_hr_spectrum(clean_bvp, self.fs, self.hr_band_hz, self._bpm_smooth)
        rejected = bool(self._bpm_smooth is not None and
                        abs(bpm-self._bpm_smooth) > self.max_rate*max(0.0, elapsed_seconds))
        ready = bpm > 0 and not rejected
        if ready:
            self._bpm_smooth = bpm
        peaks, times, ibis, valid = pulse_intervals(clean_bvp, self.fs, bpm if bpm > 0 else None)
        metrics = interval_metrics(ibis, times[1:], valid, self.frequency_hrv_min_seconds)
        hrv_available = bool(ready and len(clean_bvp)/self.fs >= self.hrv_min_seconds
                             and len(valid) >= 3 and np.mean(valid) >= 0.9)
        if not hrv_available:
            metrics = {k: None for k in metrics}
        resp = respiration_fusion(raw_bvp, clean_bvp, self.fs, self.resp_band_hz,
                                  self.respiration_min_seconds, bpm) if ready else None
        return VitalsSnapshot(
            ready=ready, bpm=bpm if ready else 0.0, respiration_brpm=resp or 0.0,
            rmssd_ms=metrics.pop("rmssd_ms") or 0.0, sdnn_ms=metrics.pop("sdnn_ms") or 0.0,
            stress_score=0.0, stress_level="NOT VALIDATED", stress_spike=False,
            peak_indices=peaks, valid_beat_count=int(valid.sum()),
            fft_bpm_axis=axis, fft_power_norm=power, hrv_available=hrv_available,
            rate_rejected=rejected, **metrics)
