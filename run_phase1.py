"""
Phase 1 Verification Script:
Tests threaded WebcamStream + FacialROIExtractor and displays live
spatial [R, G, B] skin values, valid pixel counts, and head motion telemetry.
"""

import time
from collections import deque

import cv2
import numpy as np

from src.capture.roi_extractor import FacialROIExtractor
from src.capture.webcam import WebcamStream
from src.config import RPPGConfig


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

    # Store last 300 RGB samples (~12-15 seconds)
    timestamps = deque(maxlen=300)
    rgb_buffer = deque(maxlen=300)

    window_name = "Phase 1 - Live Skin RGB & Motion Telemetry"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

    last_processed_id = -1
    start_time = time.perf_counter()
    processed_count = 0

    print("[INFO] Phase 1 running. Look at the camera, then click the video window and press 'Q' to finish.")

    try:
        while True:
            frame_id, ts, frame = stream.read()
            if frame is None or frame_id == last_processed_id:
                time.sleep(0.002)
                continue

            last_processed_id = frame_id
            result = extractor.process_frame(frame, draw_overlay=True)
            processed_count += 1
            elapsed = time.perf_counter() - start_time
            eff_fps = processed_count / elapsed if elapsed > 0 else 0.0

            display = result.annotated_frame

            # Top telemetry HUD box
            cv2.rectangle(display, (10, 10), (540, 125), (18, 20, 26), -1)

            if result.face_detected and result.mean_rgb is not None:
                timestamps.append(ts)
                rgb_buffer.append(result.mean_rgb)
                r, g, b = result.mean_rgb

                cv2.putText(
                    display,
                    f"SKIN RGB: R={r:.1f}  G={g:.1f}  B={b:.1f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 150),
                    2,
                )
                cv2.putText(
                    display,
                    f"Valid Skin Pixels: {result.valid_pixel_count} | Motion Delta: {result.motion_delta:.4f}",
                    (20, 72),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (220, 230, 240),
                    1,
                )
                cv2.putText(
                    display,
                    f"Samples Buffered: {len(rgb_buffer)} | Effective FPS: {eff_fps:.1f} | Press 'Q'",
                    (20, 102),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (180, 200, 220),
                    1,
                )
            else:
                cv2.putText(
                    display,
                    "WAITING FOR VALID SKIN ROIs - Face camera in good light",
                    (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 140, 255),
                    2,
                )

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q") or key == 27:
                break
    finally:
        extractor.close()
        stream.stop()
        cv2.destroyAllWindows()

    if len(rgb_buffer) > 10:
        arr = np.array(rgb_buffer)
        std_rgb = np.std(arr, axis=0)
        print("\n--- PHASE 1 SIGNAL SUMMARY ---")
        print(f"Samples Collected     : {len(rgb_buffer)}")
        print(f"Mean RGB Values       : R={np.mean(arr[:, 0]):.2f}, G={np.mean(arr[:, 1]):.2f}, B={np.mean(arr[:, 2]):.2f}")
        print(f"Channel Std Dev (raw) : R={std_rgb[0]:.3f}, G={std_rgb[1]:.3f}, B={std_rgb[2]:.3f}")
        print("------------------------------")


if __name__ == "__main__":
    main()