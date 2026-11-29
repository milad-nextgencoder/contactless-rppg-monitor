"""
Synthetic Signal Verification Tests for the rPPG DSP & Vitals Pipeline.
Generates synthetic RGB skin traces with known Heart Rate, Respiration Rate,
and HRV variability corrupted by simulated multiplicative illumination/motion noise,
and verifies accurate recovery.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dsp.filters import condition_pulse_signal
from src.dsp.rppg_algorithms import extract_pos_signal
from src.dsp.vitals_extractor import (
    VitalsExtractor,
    estimate_heart_rate_fft,
    estimate_respiration_rate,
)


def generate_synthetic_rgb(
    duration_sec: float = 16.0,
    fs: float = 30.0,
    true_bpm: float = 75.0,
    true_brpm: float = 15.0,
    hrv_jitter_sec: float = 0.025,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulates a 3-channel [R, G, B] facial skin signal containing:
      - Blood volume pulse (strongest in Green, weaker in Red/Blue)
      - Slow respiratory baseline modulation
      - Beat-to-beat timing variability (HRV)
      - Large shared multiplicative illumination/head-motion swing + sensor noise
    """
    rng = np.random.default_rng(seed)
    n = int(duration_sec * fs)
    t = np.arange(n, dtype=np.float64) / fs

    hr_hz = true_bpm / 60.0
    resp_hz = true_brpm / 60.0

    # Integrate instantaneous frequency with subtle beat-to-beat HRV jitter
    inst_freq = hr_hz + hrv_jitter_sec * np.sin(2.0 * np.pi * 0.35 * t)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs
    pulse_wave = np.sin(phase) + 0.35 * np.sin(2.0 * phase)

    resp_wave = np.sin(2.0 * np.pi * resp_hz * t)

    # Realistic multiplicative illumination/motion modulation (~6% swing, ~15x larger than pulse)
    illumination = 1.0 + 0.06 * np.sin(2.0 * np.pi * 0.95 * t)

    r_channel = (140.0 + 0.15 * pulse_wave + 0.25 * resp_wave) * illumination + rng.normal(0.0, 0.08, size=n)
    g_channel = (110.0 + 0.65 * pulse_wave + 0.50 * resp_wave) * illumination + rng.normal(0.0, 0.08, size=n)
    b_channel = (95.0 + 0.10 * pulse_wave + 0.20 * resp_wave) * illumination + rng.normal(0.0, 0.08, size=n)

    return np.column_stack((r_channel, g_channel, b_channel))


class TestRPPGSignalPipeline(unittest.TestCase):
    def test_vectorized_projection_matches_reference_loops(self):
        from src.dsp.rppg_algorithms import compute_raw_bvp
        rgb = np.random.default_rng(19).normal(100,1,(120,3))
        for mode in ("POS","CHROM"):
            expected = np.zeros(len(rgb))
            for start in range(len(rgb)-48+1):
                segment = rgb[start:start+48]
                r,g,b = (segment/(segment.mean(axis=0)+1e-8)).T
                if mode == "POS":
                    x,y = g-b,g+b-2*r
                    h = x + x.std()/(y.std()+1e-8)*y
                else:
                    x,y = 3*r-2*g,1.5*r+g-1.5*b
                    h = x - x.std()/(y.std()+1e-8)*y
                expected[start:start+48] += h-h.mean()
            np.testing.assert_allclose(compute_raw_bvp(rgb,mode),expected,atol=1e-10,rtol=1e-10)

    def test_filter_invalid_input_is_not_silently_clamped(self):
        from src.dsp.filters import bandpass_filter
        with self.assertRaises(ValueError):
            bandpass_filter(np.ones(100),fs=5,high_hz=3)
        with self.assertRaises(ValueError):
            bandpass_filter(np.array([0,np.nan]))

    def test_pos_recovers_exact_hr_and_respiration_under_motion(self) -> None:
        fs = 30.0
        target_bpm = 78.0
        target_brpm = 16.0

        rgb = generate_synthetic_rgb(
            duration_sec=18.0,
            fs=fs,
            true_bpm=target_bpm,
            true_brpm=target_brpm,
            hrv_jitter_sec=0.015,
            seed=101,
        )

        raw_bvp = extract_pos_signal(rgb, fs=fs)
        clean_bvp = condition_pulse_signal(raw_bvp, fs=fs)

        measured_bpm = estimate_heart_rate_fft(clean_bvp, fs=fs)
        measured_brpm = estimate_respiration_rate(raw_bvp, fs=fs)

        self.assertAlmostEqual(
            measured_bpm,
            target_bpm,
            delta=1.5,
            msg=f"Expected HR ~{target_bpm} BPM, got {measured_bpm:.2f} BPM",
        )
        self.assertAlmostEqual(
            measured_brpm,
            target_brpm,
            delta=2.0,
            msg=f"Expected Respiration ~{target_brpm} BrPM, got {measured_brpm:.2f} BrPM",
        )

    def test_rate_gate_rejects_octave_jump(self):
        t = np.arange(900)/30
        engine = VitalsExtractor()
        first = engine.analyze(np.sin(2*np.pi*t), np.sin(2*np.pi*t))
        second = engine.analyze(np.sin(4*np.pi*t), np.sin(4*np.pi*t))
        self.assertTrue(first.ready)
        self.assertFalse(second.ready)
        self.assertTrue(second.rate_rejected)
        self.assertEqual(second.stress_level, "NOT VALIDATED")

    def test_rates_and_second_harmonic(self):
        for bpm in (52, 65, 78, 100, 120, 145):
            with self.subTest(bpm=bpm):
                t = np.arange(900)/30
                phase = 2*np.pi*bpm/60*t
                wave = np.sin(phase) + 1.8*np.sin(2*phase)
                self.assertAlmostEqual(estimate_heart_rate_fft(wave), bpm, delta=1)

    def test_flat_signal_unavailable(self):
        self.assertEqual(estimate_heart_rate_fft(np.zeros(900)), 0)
        self.assertFalse(VitalsExtractor().analyze(np.zeros(900), np.zeros(900)).ready)


if __name__ == "__main__":
    unittest.main(verbosity=2)
