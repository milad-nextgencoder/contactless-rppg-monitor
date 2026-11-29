"""Shared live/offline window analysis, quality gating, dual-engine fusion and telemetry schema."""
import numpy as np
from src.dsp.fusion import fuse_roi_signals
from src.dsp.dual_fusion import DualEngineFusion, evaluate_neural_bvp
from src.dsp.vitals_extractor import VitalsExtractor, estimate_heart_rate_fft
from src.dsp.rppg_algorithms import compute_raw_bvp
from src.dsp.filters import condition_pulse_signal
from src.quality.sqi import SignalQualityAssessor


def empty_telemetry(mode="POS", reason="Collecting a continuous signal window"):
    return dict(
        ready=False, face_detected=False, fps=0.0, mode=mode, bpm=None,
        bpm_uncertainty=None,
        classical_bpm=None, classical_snr_db=-15.0, classical_sqi=0.0,
        neural_bpm=None, neural_snr_db=-15.0, neural_sqi=0.0,
        neural_waveform=[], neural_inference_ms=None,
        disagreement_bpm=None, abstained=False,
        fusion_decision="CLASSICAL_ONLY", fusion_reason="", engine_weights={},
        respiration_brpm=None, rmssd_ms=None, sdnn_ms=None, pnn50_pct=None,
        lf_power_ms2=None, hf_power_ms2=None, lf_hf_ratio=None,
        stress_score=None, stress_level="NOT VALIDATED", stress_spike=False,
        sqi_score=0.0, snr_db=-15.0, sqi_status="UNAVAILABLE", is_reliable=False,
        guidance=reason, waveform=[], peaks=[], fft_bpm=[], fft_power=[],
        forehead_sqi=0.0, left_cheek_sqi=0.0, right_cheek_sqi=0.0,
        roi_weights={}, hrv_available=False, rate_rejected=False,
    )


class WindowAnalyzer:
    def __init__(self, config):
        self.config = config
        self.engine = VitalsExtractor(
            config.target_fs, config.hr_band_hz, config.resp_band_hz,
            config.hrv_min_seconds, config.frequency_hrv_min_seconds,
            config.respiration_min_seconds, config.max_hr_change_bpm_per_second,
        )
        self.dual_fusion = DualEngineFusion(min_reliable_sqi=config.min_reliable_sqi / 100.0)

    def analyze(self, traces, mode="POS", motions=(), elapsed_seconds=0.5, neural_bvp=None):
        c = self.config
        data = empty_telemetry(mode)
        classical_mode = "POS" if mode == "DUAL" else mode
        diagnostics = {}

        if traces:
            raw, clean, quality, weights = fuse_roi_signals(
                traces, c, classical_mode, motions, diagnostics
            )
        else:
            raw, clean, quality, weights = np.array([]), np.array([]), {}, {}

        data["roi_diagnostics"] = diagnostics
        data.update({f"{k}_sqi": v for k, v in quality.items()})
        data["roi_weights"] = weights

        classical_bpm = None
        classical_snr_db = -15.0
        classical_sqi = 0.0

        if len(clean) == 0:
            data["guidance"] = "No ROI passes signal quality gates"
            if diagnostics:
                best = max(diagnostics, key=lambda name: diagnostics[name]["sqi_score"])
                qd = diagnostics[best]
                classical_sqi = float(qd["sqi_score"])
                classical_snr_db = float(qd["snr_db"])
                data.update(
                    sqi_score=qd["sqi_score"], snr_db=qd["snr_db"], sqi_status="REJECTED",
                    guidance=f"Signal rejected ({best.replace('_', ' ')}): {qd['guidance']}",
                )
                preview = condition_pulse_signal(
                    compute_raw_bvp(traces[best], classical_mode, c.target_fs),
                    c.target_fs, c.hr_band_hz,
                )
                data["waveform"] = preview[-180:].tolist()
        else:
            latest_rgb = sum(weights[k] * traces[k][-1] for k in traces)
            q = SignalQualityAssessor(c.target_fs, c.hr_band_hz, c.min_reliable_sqi).evaluate(
                clean, estimate_heart_rate_fft(clean, c.target_fs, c.hr_band_hz), motions, latest_rgb
            )
            classical_sqi = float(q.sqi_score)
            classical_snr_db = float(q.snr_db)
            data.update(
                sqi_score=q.sqi_score, snr_db=q.snr_db, sqi_status=q.status_label,
                is_reliable=q.is_reliable, guidance=q.guidance,
            )
            if q.is_reliable:
                v = self.engine.analyze(raw, clean, elapsed_seconds)
                data.update(
                    ready=v.ready, face_detected=True, rate_rejected=v.rate_rejected,
                    waveform=clean[-180:].tolist(),
                    peaks=[int(p - max(0, len(clean) - 180)) for p in v.peak_indices if p >= len(clean) - 180],
                    fft_bpm=v.fft_bpm_axis.tolist(), fft_power=v.fft_power_norm.tolist(),
                )
                if v.ready:
                    classical_bpm = float(v.bpm)
                    data.update(
                        bpm=v.bpm, respiration_brpm=v.respiration_brpm or None,
                        hrv_available=v.hrv_available,
                        rmssd_ms=v.rmssd_ms if v.hrv_available else None,
                        sdnn_ms=v.sdnn_ms if v.hrv_available else None,
                        pnn50_pct=v.pnn50_pct, lf_power_ms2=v.lf_power_ms2,
                        hf_power_ms2=v.hf_power_ms2, lf_hf_ratio=v.lf_hf_ratio,
                    )
                else:
                    data["guidance"] = "Rate change rejected; reset acquisition if the change is sustained"

        if neural_bvp is not None and len(neural_bvp) > 0:
            neural_est = evaluate_neural_bvp(neural_bvp, c.target_fs, c.hr_band_hz)
            win_samples = max(len(clean), len(neural_est.waveform))
            window_s = win_samples / max(c.target_fs, 1.0) if win_samples > 0 else 10.0

            fusion = self.dual_fusion.fuse(
                classical_bpm=classical_bpm,
                classical_snr_db=classical_snr_db,
                classical_sqi=classical_sqi / 100.0,
                neural=neural_est,
                window_seconds=window_s,
            )
            data.update(
                classical_bpm=fusion.classical_bpm,
                classical_snr_db=fusion.classical_snr_db,
                classical_sqi=fusion.classical_sqi * 100.0,
                neural_bpm=fusion.neural_bpm,
                neural_snr_db=fusion.neural_snr_db,
                neural_sqi=fusion.neural_sqi * 100.0,
                neural_waveform=neural_est.waveform[-180:].tolist() if len(neural_est.waveform) else [],
                disagreement_bpm=fusion.disagreement_bpm,
                bpm_uncertainty=fusion.uncertainty_bpm,
                fusion_decision=fusion.decision,
                fusion_reason=fusion.reason,
                engine_weights=fusion.weights,
            )

            if mode == "DUAL":
                if fusion.abstained or fusion.fused_bpm is None:
                    data.update(
                        ready=False, bpm=None, bpm_uncertainty=None,
                        abstained=True, is_reliable=False,
                        sqi_status="ABSTAINED", guidance=fusion.reason,
                    )
                else:
                    data.update(
                        ready=True, bpm=fusion.fused_bpm,
                        bpm_uncertainty=fusion.uncertainty_bpm,
                        abstained=False, is_reliable=True,
                        guidance=fusion.reason,
                    )
                    if fusion.decision == "NEURAL_ONLY":
                        data.update(
                            face_detected=True,
                            sqi_score=fusion.neural_sqi * 100.0,
                            snr_db=fusion.neural_snr_db,
                            sqi_status="NEURAL_RESCUE",
                            waveform=neural_est.waveform[-180:].tolist(),
                            peaks=[], hrv_available=False,
                            rmssd_ms=None, sdnn_ms=None, pnn50_pct=None,
                            lf_power_ms2=None, hf_power_ms2=None, lf_hf_ratio=None,
                        )

        return data
