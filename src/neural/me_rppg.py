"""
Stateful single-frame ONNX inference engine for ME-rPPG (State Space Duality).

Runs pure CPU frame-by-frame BVP extraction with variable frame-delta (dt)
support, deterministic state resets, and p50/p95 latency telemetry.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort


DEFAULT_MODEL_PATH = Path("models/me_rppg/model.onnx")
DEFAULT_STATE_PATH = Path("models/me_rppg/state.json")


@dataclass(frozen=True)
class NeuralStepResult:
    bvp_sample: float
    inference_ms: float
    dt_seconds: float
    frame_index: int


@dataclass(frozen=True)
class LatencyStats:
    frames: int
    last_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


def crop_face_36x36_from_landmarks(
    rgb_frame: np.ndarray,
    landmarks: Sequence[object],
) -> Optional[np.ndarray]:
    """
    Replicates the official ME-rPPG face crop directly from an RGB frame
    and MediaPipe landmarks. Returns float32 RGB array of shape (36, 36, 3) in [0, 1].
    """
    h, w = rgb_frame.shape[:2]
    xs = [float(lm.x) for lm in landmarks if lm.x > 0.0]
    ys = [float(lm.y) for lm in landmarks if lm.y > 0.0]
    if not xs or not ys:
        return None

    x1 = max(0, min(w - 1, round(min(xs) * w)))
    x2 = max(x1 + 1, min(w, round(max(xs) * w)))
    y1 = max(0, min(h - 1, round(min(ys) * h)))
    y2 = max(y1 + 1, min(h, round(max(ys) * h)))

    crop = rgb_frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    resized = cv2.resize(crop, (36, 36), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


class MERPPGEngine:
    """Single-frame stateful ONNX Runtime runner for ME-rPPG."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        state_path: Path | str = DEFAULT_STATE_PATH,
        intra_op_threads: int = 2,
        latency_window: int = 300,
    ) -> None:
        self.model_path = Path(model_path)
        self.state_path = Path(state_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"ME-rPPG ONNX model not found: {self.model_path}")
        if not self.state_path.exists():
            raise FileNotFoundError(f"ME-rPPG initial state not found: {self.state_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_op_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        # Cache initial states as float32 numpy arrays once so reset() is instant
        with self.state_path.open("r", encoding="utf-8") as f:
            raw_state = json.load(f)

        self._state_keys = list(raw_state.keys())
        self._initial_state: Dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float32) for k, v in raw_state.items()
        }
        self._state: Dict[str, np.ndarray] = {}
        self._latencies_ms: Deque[float] = deque(maxlen=latency_window)
        self._frame_count = 0
        self.reset()

    def reset(self) -> None:
        """Resets recurrent SSM hidden states and counters deterministically."""
        self._state = {k: v.copy() for k, v in self._initial_state.items()}
        self._latencies_ms.clear()
        self._frame_count = 0

    def step(
        self,
        face_crop_rgb_f32: np.ndarray,
        dt: float = 1.0 / 30.0,
    ) -> NeuralStepResult:
        """
        Advances the State Space Model by one frame.

        Args:
            face_crop_rgb_f32: RGB float32 array of shape (36, 36, 3) scaled to [0, 1].
            dt: Elapsed seconds since the previous frame (clamped to [1/120, 0.2]).
        """
        if face_crop_rgb_f32.shape != (36, 36, 3):
            raise ValueError(f"Expected face crop shape (36, 36, 3), got {face_crop_rgb_f32.shape}")

        img = np.ascontiguousarray(face_crop_rgb_f32, dtype=np.float32)
        if img.max() > 1.5:
            img = img / 255.0

        dt_clamped = float(np.clip(dt, 1.0 / 120.0, 0.2))
        feeds: Dict[str, np.ndarray] = {
            "arg_0.1": img[np.newaxis, np.newaxis, ...],  # (1, 1, 36, 36, 3)
            "onnx::Mul_37": np.array(dt_clamped, dtype=np.float32),  # scalar ()
            **self._state,
        }

        t0 = time.perf_counter()
        outputs = self._session.run(None, feeds)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        bvp = float(np.asarray(outputs[0]).reshape(-1)[0])
        self._state = dict(zip(self._state_keys, outputs[1:]))

        self._frame_count += 1
        self._latencies_ms.append(elapsed_ms)

        return NeuralStepResult(
            bvp_sample=bvp,
            inference_ms=elapsed_ms,
            dt_seconds=dt_clamped,
            frame_index=self._frame_count,
        )

    def latency_stats(self) -> LatencyStats:
        """Returns rolling CPU inference latency percentiles in milliseconds."""
        if not self._latencies_ms:
            return LatencyStats(frames=0, last_ms=0.0, p50_ms=0.0, p95_ms=0.0, max_ms=0.0)
        arr = np.asarray(self._latencies_ms, dtype=np.float64)
        return LatencyStats(
            frames=self._frame_count,
            last_ms=float(arr[-1]),
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            max_ms=float(np.max(arr)),
        )

    def process_clip(
        self,
        crops_rgb_f32: Sequence[np.ndarray],
        fps: float = 30.0,
        reset_before: bool = True,
    ) -> Tuple[np.ndarray, LatencyStats]:
        """Offline helper for benchmark datasets (UBFC-rPPG, SCAMPS, etc.)."""
        if reset_before:
            self.reset()
        dt = 1.0 / max(fps, 1.0)
        bvp = np.empty(len(crops_rgb_f32), dtype=np.float64)
        for i, crop in enumerate(crops_rgb_f32):
            bvp[i] = self.step(crop, dt=dt).bvp_sample
        return bvp, self.latency_stats()