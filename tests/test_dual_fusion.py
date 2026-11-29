import numpy as np

from src.dsp.dual_fusion import DualEngineFusion, EngineEstimate, evaluate_neural_bvp


def test_evaluate_neural_bvp_recovers_synthetic_heart_rate():
    fs = 30.0
    t = np.arange(0, 10.0, 1.0 / fs)
    target_bpm = 74.5
    rng = np.random.default_rng(7)
    signal = np.sin(2.0 * np.pi * (target_bpm / 60.0) * t) + 0.15 * rng.normal(size=t.size)

    est = evaluate_neural_bvp(signal, fs=fs)
    assert est.available is True
    assert est.bpm is not None
    assert abs(est.bpm - target_bpm) < 0.6
    assert est.snr_db > 6.0
    assert est.sqi > 0.6
    assert est.uncertainty_bpm is not None and est.uncertainty_bpm < 3.0


def test_dual_fusion_agrees_and_computes_weighted_bpm():
    fusion = DualEngineFusion(max_disagreement_bpm=8.0)
    neural = EngineEstimate(True, 73.0, snr_db=10.0, sqi=0.85, uncertainty_bpm=1.4, waveform=np.zeros(10))

    res = fusion.fuse(classical_bpm=71.0, classical_snr_db=6.0, classical_sqi=0.65, neural=neural)
    assert res.abstained is False
    assert res.decision == "FUSED_AGREEMENT"
    assert res.fused_bpm is not None
    # Neural has higher SNR + SQI so fused estimate should lean toward 73.0
    assert 72.0 < res.fused_bpm < 73.0
    assert res.uncertainty_bpm is not None and 0.5 <= res.uncertainty_bpm <= 3.5
    assert abs(res.weights["classical"] + res.weights["neural"] - 1.0) < 1e-6


def test_dual_fusion_abstains_on_unresolved_disagreement():
    fusion = DualEngineFusion(max_disagreement_bpm=8.0)
    neural = EngineEstimate(True, 94.0, snr_db=7.5, sqi=0.72, uncertainty_bpm=1.8, waveform=np.zeros(10))

    res = fusion.fuse(classical_bpm=70.0, classical_snr_db=7.0, classical_sqi=0.70, neural=neural)
    assert res.abstained is True
    assert res.fused_bpm is None
    assert res.decision == "ABSTAIN_DISAGREEMENT"
    assert res.disagreement_bpm == 24.0


def test_dual_fusion_neural_rescues_degraded_classical_roi():
    fusion = DualEngineFusion(min_reliable_sqi=0.45)
    neural = EngineEstimate(True, 68.5, snr_db=9.0, sqi=0.80, uncertainty_bpm=1.6, waveform=np.zeros(10))

    res = fusion.fuse(classical_bpm=112.0, classical_snr_db=-4.0, classical_sqi=0.15, neural=neural)
    assert res.abstained is False
    assert res.decision == "NEURAL_ONLY"
    assert res.fused_bpm == 68.5
    assert res.weights == {"classical": 0.0, "neural": 1.0}


def test_dual_fusion_abstains_when_both_low_quality():
    fusion = DualEngineFusion(min_reliable_sqi=0.45)
    neural = EngineEstimate(True, 80.0, snr_db=-2.0, sqi=0.20, uncertainty_bpm=4.0, waveform=np.zeros(10))

    res = fusion.fuse(classical_bpm=75.0, classical_snr_db=-3.0, classical_sqi=0.10, neural=neural)
    assert res.abstained is True
    assert res.fused_bpm is None
    assert res.decision == "ABSTAIN_LOW_QUALITY"


from src.config import RPPGConfig
from src.dsp.pipeline import WindowAnalyzer


def _make_synthetic_traces(bpm: float, fs: float = 30.0, seconds: float = 10.0):
    t = np.arange(0, seconds, 1.0 / fs)
    pulse = np.sin(2.0 * np.pi * (bpm / 60.0) * t)
    base = np.array([150.0, 120.0, 100.0])
    rgb = base[None, :] + np.column_stack([0.2 * pulse, 1.2 * pulse, 0.3 * pulse])
    return {"forehead": rgb, "left_cheek": rgb, "right_cheek": rgb}


def test_window_analyzer_dual_mode_agreement_and_abstention():
    cfg = RPPGConfig()
    analyzer = WindowAnalyzer(cfg)
    fs = cfg.target_fs
    t = np.arange(0, 10.0, 1.0 / fs)
    traces = _make_synthetic_traces(72.0, fs=fs, seconds=10.0)

    neural_agree = np.sin(2.0 * np.pi * (73.0 / 60.0) * t)
    res_ok = analyzer.analyze(traces, mode="DUAL", motions=[0.001] * len(t), neural_bvp=neural_agree)
    assert res_ok["ready"] is True
    assert res_ok["abstained"] is False
    assert res_ok["fusion_decision"] == "FUSED_AGREEMENT"
    assert 71.5 <= res_ok["bpm"] <= 73.5
    assert res_ok["bpm_uncertainty"] is not None

    analyzer2 = WindowAnalyzer(cfg)
    neural_diverge = np.sin(2.0 * np.pi * (108.0 / 60.0) * t)
    res_abstain = analyzer2.analyze(traces, mode="DUAL", motions=[0.001] * len(t), neural_bvp=neural_diverge)
    assert res_abstain["ready"] is False
    assert res_abstain["abstained"] is True
    assert res_abstain["bpm"] is None
    assert res_abstain["sqi_status"] == "ABSTAINED"


def test_window_analyzer_dual_mode_neural_rescue_when_skin_rois_empty():
    cfg = RPPGConfig()
    analyzer = WindowAnalyzer(cfg)
    fs = cfg.target_fs
    t = np.arange(0, 10.0, 1.0 / fs)
    neural_clean = np.sin(2.0 * np.pi * (68.0 / 60.0) * t)

    res = analyzer.analyze({}, mode="DUAL", motions=[], neural_bvp=neural_clean)
    assert res["ready"] is True
    assert res["abstained"] is False
    assert res["fusion_decision"] == "NEURAL_ONLY"
    assert res["sqi_status"] == "NEURAL_RESCUE"
    assert abs(res["bpm"] - 68.0) < 0.8
