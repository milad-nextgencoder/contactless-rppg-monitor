"""
Dual-Engine rPPG Fusion & Uncertainty-Aware Abstention Gate.

Combines classical skin-ROI rPPG (POS / CHROM) with stateful neural ME-rPPG:
- Evaluates the neural BVP stream's BPM, spectral SNR (dB), SQI, and
  Cramér-Rao 95% frequency uncertainty (+/- BPM).
- Fuses classical + neural estimates via quality/SNR-weighted averaging when
  both engines agree within tolerance.
- Abstains cleanly (returns fused_bpm=None with an explicit reason) when signal
  quality drops or the two engines disagree beyond threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.dsp.filters import condition_pulse_signal
from src.quality.sqi import compute_spectral_snr_db


@dataclass(frozen=True)
class EngineEstimate:
    available: bool
    bpm: Optional[float]
    snr_db: float
    sqi: float
    uncertainty_bpm: Optional[float]
    waveform: np.ndarray


@dataclass(frozen=True)
class DualFusionResult:
    fused_bpm: Optional[float]
    uncertainty_bpm: Optional[float]
    abstained: bool
    decision: str
    reason: str
    disagreement_bpm: Optional[float]
    classical_bpm: Optional[float]
    classical_snr_db: float
    classical_sqi: float
    neural_bpm: Optional[float]
    neural_snr_db: float
    neural_sqi: float
    weights: dict[str, float]


def _cramer_rao_uncertainty_bpm(
    snr_db: float,
    duration_seconds: float,
) -> float:
    """
    Approximate 95% confidence half-width (+/- BPM) for dominant-frequency
    estimation over a window of length T seconds at a given spectral SNR.
    """
    t = max(float(duration_seconds), 1.0)
    snr_lin = max(10.0 ** (float(snr_db) / 10.0), 0.1)
    sigma_hz = np.sqrt(6.0) / (2.0 * np.pi * t * np.sqrt(snr_lin))
    half_width_bpm = 1.96 * sigma_hz * 60.0
    return float(np.clip(half_width_bpm, 0.5, 15.0))


def evaluate_neural_bvp(
    raw_bvp: np.ndarray,
    fs: float,
    hr_band_hz: Tuple[float, float] = (0.7, 3.5),
    min_seconds: float = 4.0,
) -> EngineEstimate:
    """
    Conditions a neural BVP trace and extracts BPM (with parabolic peak
    interpolation), in-band spectral SNR (dB), normalized SQI [0, 1], and
    95% uncertainty (+/- BPM).
    """
    empty = np.array([], dtype=np.float64)
    arr = np.asarray(raw_bvp, dtype=np.float64).reshape(-1)
    if arr.size < int(fs * min_seconds) or not np.all(np.isfinite(arr)):
        return EngineEstimate(False, None, -15.0, 0.0, None, empty)
    if float(np.std(arr)) < 1e-8:
        return EngineEstimate(False, None, -15.0, 0.0, None, empty)

    clean = condition_pulse_signal(arr, fs, hr_band_hz)
    if clean.size < int(fs * min_seconds) or float(np.std(clean)) < 1e-8:
        return EngineEstimate(False, None, -15.0, 0.0, None, empty)

    centered = clean - np.mean(clean)
    windowed = centered * np.hanning(clean.size)
    nfft = max(4096, 1 << (clean.size * 4 - 1).bit_length())
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    power = np.abs(np.fft.rfft(windowed, n=nfft)) ** 2

    f_lo, f_hi = hr_band_hz
    band_mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(band_mask):
        return EngineEstimate(False, None, -15.0, 0.0, None, clean)

    band_freqs = freqs[band_mask]
    band_power = power[band_mask]
    peak_idx = int(np.argmax(band_power))
    peak_freq = float(band_freqs[peak_idx])

    # Parabolic sub-bin peak refinement
    if 0 < peak_idx < band_power.size - 1:
        y0, y1, y2 = band_power[peak_idx - 1], band_power[peak_idx], band_power[peak_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-18:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            df = float(band_freqs[1] - band_freqs[0])
            peak_freq = float(np.clip(peak_freq + delta * df, f_lo, f_hi))

    bpm = float(peak_freq * 60.0)
    snr_db = compute_spectral_snr_db(
        clean_bvp=clean,
        bpm=bpm,
        fs=fs,
        hr_band_hz=hr_band_hz,
    )
    sqi = float(np.clip((snr_db + 3.0) / 15.0, 0.0, 1.0))

    duration_s = clean.size / max(fs, 1.0)
    unc_bpm = _cramer_rao_uncertainty_bpm(snr_db, duration_s)

    return EngineEstimate(
        available=True,
        bpm=float(peak_freq * 60.0),
        snr_db=snr_db,
        sqi=sqi,
        uncertainty_bpm=unc_bpm,
        waveform=clean,
    )


class DualEngineFusion:
    """
    Fuses classical POS/CHROM and neural ME-rPPG heart-rate estimates with
    explicit cross-engine agreement checking and abstention.
    """

    def __init__(
        self,
        max_disagreement_bpm: float = 8.0,
        min_reliable_sqi: float = 0.45,
        override_snr_margin_db: float = 6.0,
        override_min_sqi: float = 0.70,
    ) -> None:
        self.max_disagreement_bpm = max_disagreement_bpm
        self.min_reliable_sqi = min_reliable_sqi
        self.override_snr_margin_db = override_snr_margin_db
        self.override_min_sqi = override_min_sqi

    def fuse(
        self,
        classical_bpm: Optional[float],
        classical_snr_db: float,
        classical_sqi: float,
        neural: Optional[EngineEstimate],
        window_seconds: float = 10.0,
    ) -> DualFusionResult:
        c_ok = (
            classical_bpm is not None
            and np.isfinite(classical_bpm)
            and classical_sqi >= self.min_reliable_sqi
        )
        n_ok = (
            neural is not None
            and neural.available
            and neural.bpm is not None
            and np.isfinite(neural.bpm)
            and neural.sqi >= self.min_reliable_sqi
        )

        n_bpm = neural.bpm if (neural and neural.available) else None
        n_snr = neural.snr_db if neural else -15.0
        n_sqi = neural.sqi if neural else 0.0

        c_unc = _cramer_rao_uncertainty_bpm(classical_snr_db, window_seconds) if c_ok else None
        n_unc = (
            neural.uncertainty_bpm
            if (n_ok and neural is not None and neural.uncertainty_bpm is not None)
            else (_cramer_rao_uncertainty_bpm(n_snr, window_seconds) if n_ok else None)
        )

        # Case 1: Both engines meet quality gates
        if c_ok and n_ok and classical_bpm is not None and n_bpm is not None:
            diff = abs(float(classical_bpm) - float(n_bpm))

            if diff <= self.max_disagreement_bpm:
                w_c_raw = max(classical_sqi, 0.05) * (10.0 ** (np.clip(classical_snr_db, -10.0, 20.0) / 20.0))
                w_n_raw = max(n_sqi, 0.05) * (10.0 ** (np.clip(n_snr, -10.0, 20.0) / 20.0))
                total = w_c_raw + w_n_raw
                w_c, w_n = float(w_c_raw / total), float(w_n_raw / total)

                fused = w_c * float(classical_bpm) + w_n * float(n_bpm)
                # Combine weighted intrinsic uncertainty + cross-engine spread in quadrature
                var_intrinsic = (w_c * (c_unc or 2.0)) ** 2 + (w_n * (n_unc or 2.0)) ** 2
                unc = float(np.clip(np.sqrt(var_intrinsic + (0.5 * diff) ** 2), 0.5, 15.0))

                return DualFusionResult(
                    fused_bpm=fused,
                    uncertainty_bpm=unc,
                    abstained=False,
                    decision="FUSED_AGREEMENT",
                    reason=f"POS and ME-rPPG agree within {diff:.1f} BPM",
                    disagreement_bpm=diff,
                    classical_bpm=float(classical_bpm),
                    classical_snr_db=float(classical_snr_db),
                    classical_sqi=float(classical_sqi),
                    neural_bpm=float(n_bpm),
                    neural_snr_db=float(n_snr),
                    neural_sqi=float(n_sqi),
                    weights={"classical": w_c, "neural": w_n},
                )

            # Disagreement exceeds threshold: allow single-engine fallback only if
            # one engine has an overwhelming SNR + SQI dominance; otherwise abstain.
            if (
                classical_sqi >= self.override_min_sqi
                and (classical_snr_db - n_snr) >= self.override_snr_margin_db
            ):
                return DualFusionResult(
                    fused_bpm=float(classical_bpm),
                    uncertainty_bpm=float(min(15.0, (c_unc or 2.0) + 0.25 * diff)),
                    abstained=False,
                    decision="CLASSICAL_DOMINANT_FALLBACK",
                    reason=f"Engines diverged ({diff:.1f} BPM); classical SNR dominant (+{classical_snr_db - n_snr:.1f} dB)",
                    disagreement_bpm=diff,
                    classical_bpm=float(classical_bpm),
                    classical_snr_db=float(classical_snr_db),
                    classical_sqi=float(classical_sqi),
                    neural_bpm=float(n_bpm),
                    neural_snr_db=float(n_snr),
                    neural_sqi=float(n_sqi),
                    weights={"classical": 1.0, "neural": 0.0},
                )

            if (
                n_sqi >= self.override_min_sqi
                and (n_snr - classical_snr_db) >= self.override_snr_margin_db
            ):
                return DualFusionResult(
                    fused_bpm=float(n_bpm),
                    uncertainty_bpm=float(min(15.0, (n_unc or 2.0) + 0.25 * diff)),
                    abstained=False,
                    decision="NEURAL_DOMINANT_FALLBACK",
                    reason=f"Engines diverged ({diff:.1f} BPM); ME-rPPG SNR dominant (+{n_snr - classical_snr_db:.1f} dB)",
                    disagreement_bpm=diff,
                    classical_bpm=float(classical_bpm),
                    classical_snr_db=float(classical_snr_db),
                    classical_sqi=float(classical_sqi),
                    neural_bpm=float(n_bpm),
                    neural_snr_db=float(n_snr),
                    neural_sqi=float(n_sqi),
                    weights={"classical": 0.0, "neural": 1.0},
                )

            return DualFusionResult(
                fused_bpm=None,
                uncertainty_bpm=None,
                abstained=True,
                decision="ABSTAIN_DISAGREEMENT",
                reason=f"Abstained: POS ({classical_bpm:.1f}) and ME-rPPG ({n_bpm:.1f}) diverged by {diff:.1f} BPM",
                disagreement_bpm=diff,
                classical_bpm=float(classical_bpm),
                classical_snr_db=float(classical_snr_db),
                classical_sqi=float(classical_sqi),
                neural_bpm=float(n_bpm),
                neural_snr_db=float(n_snr),
                neural_sqi=float(n_sqi),
                weights={"classical": 0.0, "neural": 0.0},
            )

        # Case 2: Only classical engine passes quality gate
        if c_ok and classical_bpm is not None:
            return DualFusionResult(
                fused_bpm=float(classical_bpm),
                uncertainty_bpm=c_unc,
                abstained=False,
                decision="CLASSICAL_ONLY",
                reason="Classical engine reliable; neural engine unavailable or low SQI",
                disagreement_bpm=abs(float(classical_bpm) - float(n_bpm)) if n_bpm is not None else None,
                classical_bpm=float(classical_bpm),
                classical_snr_db=float(classical_snr_db),
                classical_sqi=float(classical_sqi),
                neural_bpm=n_bpm,
                neural_snr_db=float(n_snr),
                neural_sqi=float(n_sqi),
                weights={"classical": 1.0, "neural": 0.0},
            )

        # Case 3: Only neural engine passes quality gate
        if n_ok and n_bpm is not None:
            return DualFusionResult(
                fused_bpm=float(n_bpm),
                uncertainty_bpm=n_unc,
                abstained=False,
                decision="NEURAL_ONLY",
                reason="ME-rPPG reliable while classical skin-ROI quality is degraded",
                disagreement_bpm=abs(float(classical_bpm) - float(n_bpm)) if classical_bpm is not None else None,
                classical_bpm=classical_bpm,
                classical_snr_db=float(classical_snr_db),
                classical_sqi=float(classical_sqi),
                neural_bpm=float(n_bpm),
                neural_snr_db=float(n_snr),
                neural_sqi=float(n_sqi),
                weights={"classical": 0.0, "neural": 1.0},
            )

        # Case 4: Neither engine passes quality gate
        return DualFusionResult(
            fused_bpm=None,
            uncertainty_bpm=None,
            abstained=True,
            decision="ABSTAIN_LOW_QUALITY",
            reason="Abstained: neither classical nor neural engine passed SQI gate",
            disagreement_bpm=None,
            classical_bpm=classical_bpm,
            classical_snr_db=float(classical_snr_db),
            classical_sqi=float(classical_sqi),
            neural_bpm=n_bpm,
            neural_snr_db=float(n_snr),
            neural_sqi=float(n_sqi),
            weights={"classical": 0.0, "neural": 0.0},
        )