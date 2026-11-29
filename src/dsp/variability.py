"""Exploratory optical pulse-rate variability; not ECG NN-interval HRV."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, welch, detrend, hilbert


def pulse_intervals(wave, fs, bpm=None):
    wave = np.asarray(wave, dtype=float)
    if wave.ndim != 1 or not np.isfinite(wave).all() or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Expected a finite one-dimensional waveform and positive sampling rate")
    if len(wave) < 3:
        return np.array([],int), np.array([]), np.array([]), np.array([],bool)
    distance = max(1, int(fs * (60 / bpm * 0.65 if bpm and bpm > 0 else 0.35)))
    peaks, _ = find_peaks(wave, distance=distance, prominence=max(0.35 * np.std(wave), 1e-8))
    # Discard filter edge transients; refine each peak to sub-sample timing.
    peaks = peaks[(peaks >= fs) & (peaks < len(wave) - fs)]
    refined = peaks.astype(float)
    for i, p in enumerate(peaks):
        a, b, c = wave[p-1:p+2]
        denom = a - 2*b + c
        if abs(denom) > 1e-12:
            refined[i] += np.clip(0.5*(a-c)/denom, -0.5, 0.5)
    times = refined / fs
    ibis = np.diff(times) * 1000
    valid = (ibis >= 330) & (ibis <= 1450)
    if valid.any():
        median = np.median(ibis[valid])
        valid &= np.abs(ibis - median) <= 0.25 * median
    return peaks, times, ibis, valid


def interval_metrics(ibis_ms, times_sec=None, valid=None, min_frequency_seconds=300):
    ibis = np.asarray(ibis_ms, dtype=float)
    mask = np.isfinite(ibis) if valid is None else np.asarray(valid, bool) & np.isfinite(ibis)
    result = dict(rmssd_ms=None, sdnn_ms=None, pnn50_pct=None, lf_power_ms2=None,
                  hf_power_ms2=None, lf_hf_ratio=None)
    if mask.sum() < 3:
        return result
    # Never create artificial adjacency across rejected intervals.
    diffs = np.diff(ibis)[mask[:-1] & mask[1:]]
    result["sdnn_ms"] = float(np.std(ibis[mask], ddof=1))
    if len(diffs):
        result["rmssd_ms"] = float(np.sqrt(np.mean(diffs**2)))
        result["pnn50_pct"] = float(100*np.mean(np.abs(diffs) > 50))
    if times_sec is None or not mask.all():
        return result
    times = np.asarray(times_sec, float)
    if len(times) != len(ibis) or np.any(np.diff(times) <= 0):
        raise ValueError("Interval times must be strictly increasing and aligned")
    if times[-1] - times[0] < min_frequency_seconds:
        return result
    grid = np.arange(times[0], times[-1], 0.25)
    tachogram = PchipInterpolator(times, ibis)(grid)
    f, psd = welch(tachogram, fs=4, nperseg=min(1024, len(grid)), detrend="linear")
    def power(lo, hi):
        inside = (f > lo) & (f < hi)
        x = np.r_[lo, f[inside], hi]
        y = np.interp(x, f, psd)
        return float(trapezoid(y, x))
    lf, hf = power(0.04, 0.15), power(0.15, 0.40)
    result.update(lf_power_ms2=lf, hf_power_ms2=hf, lf_hf_ratio=lf/hf if hf > 1e-8 else None)
    return result


def respiration_fusion(raw, clean, fs, band=(0.15, 0.40), min_seconds=30, bpm=None):
    """Combine baseline, pulse amplitude envelope and RSA spectra; abstain on disagreement."""
    if len(raw)/fs < min_seconds:
        return None
    _, times, ibis, valid = pulse_intervals(clean, fs, bpm)
    candidates = [np.asarray(raw), np.abs(hilbert(clean))]
    if len(ibis) >= 8 and valid.all():
        grid = np.arange(times[1], times[-1], 1/fs)
        if len(grid)/fs >= min_seconds - 4:
            candidates.append(PchipInterpolator(times[1:], ibis)(grid))
    estimates = []
    for x in candidates:
        x = detrend(x)
        if np.std(x) < 1e-8:
            continue
        f, p = welch(x, fs, nperseg=len(x), nfft=max(4096, len(x)))
        m = (f >= band[0]) & (f <= band[1])
        if not m.any() or p[m].sum() <= 1e-12:
            continue
        fb, pb = f[m], p[m]
        idx = np.argmax(pb)
        concentration = pb[np.abs(fb-fb[idx]) <= 0.04].sum()/pb.sum()
        if concentration >= 0.45:
            estimates.append((float(fb[idx]*60), float(concentration)))
    if not estimates:
        return None
    best = max(estimates, key=lambda e: sum(w for r,w in estimates if abs(r-e[0]) <= 3))
    cluster = [(r,w) for r,w in estimates if abs(r-best[0]) <= 3]
    if len(estimates) > 1 and len(cluster) == 1:
        return None
    return float(np.average([r for r,w in cluster], weights=[w for r,w in cluster]))
