"""
Phase 2 Verification Script:
Runs live Webcam -> Facial ROI -> Uniform Resampler -> POS/CHROM -> Bandpass Filter,
and renders a live scrolling pulse waveform HUD at the bottom of the video feed.
Controls:
  - Press 'M' to switch between POS, CHROM, and GREEN algorithms
  - Press 'Q' to quit and print signal diagnostics
"""

import time
from collections import deque
from typing import List

import cv2
import numpy as np

from src.capture.roi_extractor import FacialROIExtractor
from src.capture.webcam import WebcamStream
from src.config import RPPGConfig
from src.dsp.filters import condition_pulse_signal
from src.dsp.resampler import resample_rgb_series
from src.dsp.rppg_algorithms import AlgorithmName, compute_raw_bvp


def draw_waveform_panel(
    frame: np.ndarray,
    waveform: np.ndarray,
    method: str,
    calibration_progress: float,
) -> None:
    """Draws an ECG-style live scrolling pulse waveform panel at the bottom of the frame."""
    h, w, _ = frame.shape
    panel_h = 130
    y_top = h - panel_h

    # Dark translucent background panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_top), (w, h), (15, 18, 24), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Subtle horizontal grid lines
    cv2.line(frame, (0, y_top), (w, y_top), (60, 70, 85), 1)
    mid_y = y_top + panel_h // 2
    cv2.line(frame, (0, mid_y), (w, mid_y), (35, 42, 52), 1)

    cv2.putText(
        frame,
        f"LIVE BVP PULSE WAVEFORM [{method}]  |  Press 'M' to switch mode, 'Q' to quit",
        (14, y_top + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (180, 210, 230),
        1,
    )

    if calibration_progress < 1.0 or waveform.shape[0] < 30:
        pct = int(calibration_progress * 100)
        cv2.putText(
            frame,
            f"Calibrating signal buffer... {pct}% (Hold steady in good light)",
            (14, mid_y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 180, 255),
            2,
        )
        return

    # Display the most recent 6 seconds (180 samples at 30 Hz)
    display_samples = waveform[-180:]
    clipped = np.clip(display_samples, -3.0, 3.0)

    xs = np.linspace(14, w - 14, num=clipped.shape[0], dtype=np.int32)
    # Map [-3, +3] to vertical pixel coordinates inside the panel
    usable_half_h = (panel_h - 42) / 2.0
    ys = (mid_y + 10 - (clipped / 3.0) * usable_half_h).astype(np.int32)

    pts = np.column_stack((xs, ys)).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=False, color=(0, 255, 140), thickness=2, lineType=cv2.LINE_AA)


def main() -> None:
    print("Investigational Research Software - Not an FDA-Cleared Medical Device")
    config = RPPGConfig()
    stream = WebcamStream(
        camera_index=config.camera_index,
        width=config.frame_width,
        height=config.frame_height,
        fps=config.requested_fps,
        mirror=config.mirror_frame,
    ).start()

    extractor = FacialROIExtractor(config)

    max_raw_samples = int(config.window_seconds * 35)
    timestamps: deque[float] = deque(maxlen=max_raw_samples)
    rgb_buffer: deque[np.ndarray] = deque(maxlen=max_raw_samples)

    modes: List[AlgorithmName] = ["POS", "CHROM", "GREEN"]
    mode_idx = 0

    window_name = "Phase 2 - Live Filtered rPPG Pulse Wave"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

    last_processed_id = -1
    latest_clean_wave = np.array([], dtype=np.float64)
    min_calibration_sec = 4.0

    print("[INFO] Phase 2 running. Sit still for 4 seconds to watch your live pulse wave appear!")

    try:
        while True:
            frame_id, ts, frame = stream.read()
            if frame is None or frame_id == last_processed_id:
                time.sleep(0.002)
                continue

            last_processed_id = frame_id
            result = extractor.process_frame(frame, draw_overlay=True)
            display = result.annotated_frame

            if result.face_detected and result.mean_rgb is not None:
                timestamps.append(ts)
                rgb_buffer.append(result.mean_rgb)

            duration_sec = (timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
            cal_progress = min(duration_sec / min_calibration_sec, 1.0)
            current_mode: AlgorithmName = modes[mode_idx]

            if cal_progress >= 1.0:
                _, uniform_rgb = resample_rgb_series(
                    list(timestamps),
                    list(rgb_buffer),
                    target_fs=config.target_fs,
                )
                if uniform_rgb.shape[0] >= 90:
                    raw_bvp = compute_raw_bvp(
                        uniform_rgb,
                        method=current_mode,
                        fs=config.target_fs,
                    )
                    latest_clean_wave = condition_pulse_signal(
                        raw_bvp,
                        fs=config.target_fs,
                        hr_band_hz=config.hr_band_hz,
                    )

            draw_waveform_panel(display, latest_clean_wave, current_mode, cal_progress)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("m") or key == ord("M"):
                mode_idx = (mode_idx + 1) % len(modes)
                print(f"[INFO] Switched rPPG algorithm to: {modes[mode_idx]}")
            elif key == ord("q") or key == ord("Q") or key == 27:
                break
    finally:
        extractor.close()
        stream.stop()
        cv2.destroyAllWindows()

    if latest_clean_wave.shape[0] >= 90:
        peak_to_peak = float(np.max(latest_clean_wave) - np.min(latest_clean_wave))
        print("\n--- PHASE 2 WAVEFORM SUMMARY ---")
        print(f"Active Algorithm      : {modes[mode_idx]}")
        print(f"Resampled Grid Length : {latest_clean_wave.shape[0]} samples @ {config.target_fs} Hz")
        print(f"Normalized Peak-Peak  : {peak_to_peak:.2f} sigma")
        print("--------------------------------")


if __name__ == "__main__":
    main()