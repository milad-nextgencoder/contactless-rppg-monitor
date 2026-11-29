"""
Signal Quality Index (SQI) & Real-World Reliability Guardrails.
Evaluates:
  1. Spectral Signal-to-Noise Ratio (SNR) around the detected heart rate
  2. Facial landmark motion stability
  3. Skin luminance (under-exposure / over-exposure check)
Produces a unified 0-100 quality score and actionable user guidance.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.signal import detrend


@dataclass
class SignalQualityReport:
    sqi_score: float          # Overall 0-100 reliability score
    snr_db: float             # Spectral SNR in decibels
    snr_score: float          # 0-100 sub-score
    motion_score: float       # 0-100 sub-score
    lighting_score: float     # 0-100 sub-score
    is_reliable: bool         # Passes heuristic gates; not proof of physiological accuracy
    status_label: str         # "EXCELLENT", "GOOD", "FAIR", or "POOR"
    guidance: str             # Actionable feedback for the user


def compute_spectral_snr_db(
    clean_bvp: np.ndarray,
    bpm: float,
    fs: float = 30.0,
    hr_band_hz: Tuple[float, float] = (0.70, 3.00),
) -> float:
    """
    Computes Signal-to-Noise Ratio (in dB) by comparing spectral power concentrated
    around the fundamental heart rate (and its 2nd harmonic) against remaining
    in-band noise power.
    """
    n = clean_bvp.shape[0]
    if n < int(fs * 4.0) or bpm <= 0.0:
        return -10.0

    windowed = detrend(clean_bvp, type="linear") * np.hanning(n)
    nfft = max(4096, 1 << int(np.ceil(np.log2(n * 8))))
    psd = np.abs(np.fft.rfft(windowed, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    in_band = (freqs >= hr_band_hz[0]) & (freqs <= hr_band_hz[1])
    total_power = float(np.sum(psd[in_band]))
    if total_power <= 1e-12:
        return -10.0

    f0 = bpm / 60.0
    f1 = 2.0 * f0

    # Fundamental peak window (+/- 0.12 Hz = +/- 7.2 BPM) + 2nd harmonic window
    fund_mask = in_band & (np.abs(freqs - f0) <= 0.12)
    harm_mask = in_band & (np.abs(freqs - f1) <= 0.15)
    signal_mask = fund_mask | harm_mask

    signal_power = float(np.sum(psd[signal_mask]))
    noise_power = max(total_power - signal_power, 1e-12)

    snr_db = 10.0 * np.log10(max(signal_power, 1e-12) / noise_power)
    return float(np.clip(snr_db, -15.0, 20.0))


class SignalQualityAssessor:
    """Combines spectral SNR, head motion, and skin lighting into a live SQI score."""

    def __init__(
        self,
        fs: float = 30.0,
        hr_band_hz: Tuple[float, float] = (0.70, 3.00),
        min_reliable_sqi: float = 45.0,
    ) -> None:
        self.fs = fs
        self.hr_band_hz = hr_band_hz
        self.min_reliable_sqi = min_reliable_sqi

    def _score_motion(self, recent_motions: Sequence[float]) -> float:
        if len(recent_motions) == 0:
            return 85.0
        arr = np.asarray(recent_motions, dtype=np.float64)
        mean_motion = float(np.mean(arr))
        # Normalized nose displacement per frame: <= 0.0025 is very still, >= 0.018 is heavy movement
        score = (0.018 - mean_motion) / (0.018 - 0.0025) * 100.0
        return float(np.clip(score, 0.0, 100.0))

    def _score_lighting(self, latest_rgb: Optional[np.ndarray]) -> float:
        if latest_rgb is None or latest_rgb.shape[0] < 3:
            return 0.0
        r, g, b = float(latest_rgb[0]), float(latest_rgb[1]), float(latest_rgb[2])
        luminance = 0.299 * r + 0.587 * g + 0.114 * b

        # Ideal facial skin luminance sits roughly between 45 and 215 (on 0-255 scale)
        if 45.0 <= luminance <= 215.0:
            return 100.0
        if luminance < 45.0:
            return float(np.clip((luminance - 15.0) / (45.0 - 15.0) * 100.0, 0.0, 100.0))
        return float(np.clip((250.0 - luminance) / (250.0 - 215.0) * 100.0, 0.0, 100.0))

    def evaluate(
        self,
        clean_bvp: np.ndarray,
        bpm: float,
        recent_motions: Sequence[float],
        latest_rgb: Optional[np.ndarray],
        face_detected: bool = True,
    ) -> SignalQualityReport:
        """Evaluates overall signal trustworthiness and returns coaching guidance."""
        if not face_detected or latest_rgb is None:
            return SignalQualityReport(
                sqi_score=0.0,
                snr_db=-15.0,
                snr_score=0.0,
                motion_score=0.0,
                lighting_score=0.0,
                is_reliable=False,
                status_label="NO FACE",
                guidance="Center your face inside the camera frame",
            )

        snr_db = compute_spectral_snr_db(
            clean_bvp=clean_bvp,
            bpm=bpm,
            fs=self.fs,
            hr_band_hz=self.hr_band_hz,
        )
        # Map SNR from [-6 dB .. +9 dB] into [0 .. 100]
        snr_score = float(np.clip((snr_db + 6.0) / 15.0 * 100.0, 0.0, 100.0))
        motion_score = self._score_motion(recent_motions)
        lighting_score = self._score_lighting(latest_rgb)

        overall_sqi = float(
            np.clip(0.55 * snr_score + 0.25 * motion_score + 0.20 * lighting_score, 0.0, 100.0)
        )
        is_reliable = bool(overall_sqi >= self.min_reliable_sqi and snr_score >= 30.0
                           and motion_score >= 50.0 and lighting_score >= 45.0)

        if overall_sqi >= 75.0:
            status_label = "EXCELLENT"
        elif overall_sqi >= 55.0:
            status_label = "GOOD"
        elif overall_sqi >= self.min_reliable_sqi:
            status_label = "FAIR"
        else:
            status_label = "POOR"

        if lighting_score < 45.0:
            lum = 0.299 * latest_rgb[0] + 0.587 * latest_rgb[1] + 0.114 * latest_rgb[2]
            if lum < 45.0:
                guidance = "Low facial light — face a window or steady lamp"
            else:
                guidance = "Harsh glare on skin — reduce direct bright light"
        elif motion_score < 50.0:
            guidance = "Head movement detected — pulse variability estimates withheld"
        elif snr_score < 35.0:
            guidance = "Weak pulse lock — sit still and look toward camera"
        else:
            guidance = "Signal passes research quality gates; accuracy remains unverified"

        return SignalQualityReport(
            sqi_score=overall_sqi,
            snr_db=snr_db,
            snr_score=snr_score,
            motion_score=motion_score,
            lighting_score=lighting_score,
            is_reliable=is_reliable,
            status_label=status_label,
            guidance=guidance,
        )
