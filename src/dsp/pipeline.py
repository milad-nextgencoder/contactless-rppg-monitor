"""Shared live/offline window analysis, quality gating and telemetry schema."""
import numpy as np
from src.dsp.fusion import fuse_roi_signals
from src.dsp.vitals_extractor import VitalsExtractor, estimate_heart_rate_fft
from src.dsp.rppg_algorithms import compute_raw_bvp
from src.dsp.filters import condition_pulse_signal
from src.quality.sqi import SignalQualityAssessor


def empty_telemetry(mode="POS", reason="Collecting a continuous signal window"):
    return dict(ready=False, face_detected=False, fps=0.0, mode=mode, bpm=None,
                respiration_brpm=None, rmssd_ms=None, sdnn_ms=None, pnn50_pct=None,
                lf_power_ms2=None, hf_power_ms2=None, lf_hf_ratio=None,
                stress_score=None, stress_level="NOT VALIDATED", stress_spike=False,
                sqi_score=0.0, snr_db=-15.0, sqi_status="UNAVAILABLE", is_reliable=False,
                guidance=reason, waveform=[], peaks=[], fft_bpm=[], fft_power=[],
                forehead_sqi=0.0, left_cheek_sqi=0.0, right_cheek_sqi=0.0,
                roi_weights={}, hrv_available=False, rate_rejected=False)


class WindowAnalyzer:
    def __init__(self, config):
        self.config = config
        self.engine = VitalsExtractor(config.target_fs, config.hr_band_hz, config.resp_band_hz,
                                      config.hrv_min_seconds, config.frequency_hrv_min_seconds,
                                      config.respiration_min_seconds, config.max_hr_change_bpm_per_second)

    def analyze(self, traces, mode="POS", motions=(), elapsed_seconds=0.5):
        c = self.config
        data = empty_telemetry(mode)
        diagnostics = {}
        raw, clean, quality, weights = fuse_roi_signals(traces, c, mode, motions, diagnostics)
        data["roi_diagnostics"] = diagnostics
        data.update({f"{k}_sqi": v for k,v in quality.items()})
        data["roi_weights"] = weights
        if len(clean) == 0:
            data["guidance"] = "No ROI passes signal quality gates"
            if diagnostics:
                best = max(diagnostics, key=lambda name: diagnostics[name]["sqi_score"])
                q = diagnostics[best]
                data.update(sqi_score=q["sqi_score"], snr_db=q["snr_db"], sqi_status="REJECTED",
                            guidance=f"Signal rejected ({best.replace('_', ' ')}): {q['guidance']}")
                preview = condition_pulse_signal(compute_raw_bvp(traces[best], mode, c.target_fs),
                                                 c.target_fs, c.hr_band_hz)
                data["waveform"] = preview[-180:].tolist()
            return data
        latest_rgb = sum(weights[k]*traces[k][-1] for k in traces)
        q = SignalQualityAssessor(c.target_fs, c.hr_band_hz, c.min_reliable_sqi).evaluate(
            clean, estimate_heart_rate_fft(clean, c.target_fs, c.hr_band_hz), motions, latest_rgb)
        data.update(sqi_score=q.sqi_score, snr_db=q.snr_db, sqi_status=q.status_label,
                    is_reliable=q.is_reliable, guidance=q.guidance)
        if not q.is_reliable:
            return data
        v = self.engine.analyze(raw, clean, elapsed_seconds)
        data.update(ready=v.ready, face_detected=True, rate_rejected=v.rate_rejected,
                    waveform=clean[-180:].tolist(),
                    peaks=[int(p-max(0,len(clean)-180)) for p in v.peak_indices if p>=len(clean)-180],
                    fft_bpm=v.fft_bpm_axis.tolist(), fft_power=v.fft_power_norm.tolist())
        if v.ready:
            data.update(bpm=v.bpm, respiration_brpm=v.respiration_brpm or None,
                        hrv_available=v.hrv_available,
                        rmssd_ms=v.rmssd_ms if v.hrv_available else None,
                        sdnn_ms=v.sdnn_ms if v.hrv_available else None,
                        pnn50_pct=v.pnn50_pct, lf_power_ms2=v.lf_power_ms2,
                        hf_power_ms2=v.hf_power_ms2, lf_hf_ratio=v.lf_hf_ratio)
        else:
            data["guidance"] = "Rate change rejected; reset acquisition if the change is sustained"
        return data
