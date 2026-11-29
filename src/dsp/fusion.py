"""Window-wise independent ROI projection and spectral quality weighting."""
import numpy as np
from src.dsp.rppg_algorithms import compute_raw_bvp
from src.dsp.filters import condition_pulse_signal
from src.dsp.vitals_extractor import estimate_heart_rate_fft
from src.quality.sqi import SignalQualityAssessor


def fuse_roi_signals(traces, config, mode="POS", motions=(), diagnostics=None):
    quality = {name: 0.0 for name in config.roi_weights}
    weights = quality.copy()
    candidates = {}
    assessor = SignalQualityAssessor(config.target_fs, config.hr_band_hz, config.min_reliable_sqi)
    lengths = {len(v) for v in traces.values()}
    if len(lengths) > 1:
        raise ValueError("ROI traces must share one time grid")
    for name, rgb in traces.items():
        if name not in weights or len(rgb) < config.target_fs*4 or not np.isfinite(rgb).all():
            continue
        raw = compute_raw_bvp(rgb, mode, config.target_fs)
        clean = condition_pulse_signal(raw, config.target_fs, config.hr_band_hz)
        bpm = estimate_heart_rate_fft(clean, config.target_fs, config.hr_band_hz)
        q = assessor.evaluate(clean, bpm, motions, rgb[-1])
        if diagnostics is not None:
            diagnostics[name] = dict(vars(q))
        quality[name] = q.sqi_score
        if q.is_reliable and np.std(raw) > 1e-8:
            weights[name] = config.roi_weights[name] * 10**(q.snr_db/10)
            candidates[name] = (raw, clean, bpm)
    if not candidates or sum(weights.values()) <= 0:
        return np.array([]), np.array([]), quality, weights
    anchor = max(candidates, key=lambda name: weights[name])
    ref = candidates[anchor][1]
    for name, (_, _, bpm) in candidates.items():
        if abs(bpm-candidates[anchor][2]) > 12:
            weights[name] = 0.0
    total = sum(weights.values())
    weights = {k: v/total for k,v in weights.items()}
    fused = np.zeros_like(ref)
    for name, (raw, clean, _) in candidates.items():
        sign = 1 if np.dot(clean, ref) >= 0 else -1
        fused += weights[name] * sign * (raw-np.mean(raw))/np.std(raw)
    return fused, condition_pulse_signal(fused, config.target_fs, config.hr_band_hz), quality, weights
