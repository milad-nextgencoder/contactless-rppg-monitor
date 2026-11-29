import numpy as np
import pytest

from src.neural.me_rppg import DEFAULT_MODEL_PATH, DEFAULT_STATE_PATH, MERPPGEngine


@pytest.mark.skipif(
    not (DEFAULT_MODEL_PATH.exists() and DEFAULT_STATE_PATH.exists()),
    reason="ME-rPPG ONNX weights not present locally",
)
def test_me_rppg_stateful_step_and_determinism():
    engine = MERPPGEngine()
    rng = np.random.default_rng(42)
    frames = [rng.uniform(0.2, 0.8, size=(36, 36, 3)).astype(np.float32) for _ in range(15)]

    bvp_run1, stats1 = engine.process_clip(frames, fps=30.0, reset_before=True)
    bvp_run2, _ = engine.process_clip(frames, fps=30.0, reset_before=True)

    assert bvp_run1.shape == (15,)
    assert np.all(np.isfinite(bvp_run1))
    assert np.allclose(bvp_run1, bvp_run2, atol=1e-6)
    assert stats1.frames == 15
    assert stats1.p50_ms > 0.0


@pytest.mark.skipif(
    not (DEFAULT_MODEL_PATH.exists() and DEFAULT_STATE_PATH.exists()),
    reason="ME-rPPG ONNX weights not present locally",
)
def test_me_rppg_variable_dt_and_shape_validation():
    engine = MERPPGEngine()
    crop = np.full((36, 36, 3), 0.5, dtype=np.float32)

    r1 = engine.step(crop, dt=1.0 / 24.0)
    r2 = engine.step(crop, dt=1.0 / 60.0)
    assert np.isfinite(r1.bvp_sample) and np.isfinite(r2.bvp_sample)

    with pytest.raises(ValueError):
        engine.step(np.zeros((64, 64, 3), dtype=np.float32))