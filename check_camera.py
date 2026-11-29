"""
Phase 0: Hardware & Face Tracking Sanity Check
Verifies webcam access, measures true FPS, forces the preview window on top,
and confirms MediaPipe Face Landmarker isolates skin regions smoothly on CPU.
"""

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "models/face_landmarker.task"

FOREHEAD_IDX = [109, 10, 338, 297, 299, 337, 151, 108, 69, 67]
LEFT_CHEEK_IDX = [118, 119, 120, 47, 126, 209, 49, 129, 203, 205, 50, 117]
RIGHT_CHEEK_IDX = [347, 348, 349, 277, 355, 429, 279, 358, 423, 425, 280, 346]


def ensure_model_downloaded() -> Path:
    """Downloads the lightweight MediaPipe Face Landmarker model if not present."""
    if MODEL_PATH.exists():
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading face landmarker model to {MODEL_PATH}...")

    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    print("[INFO] Model download complete.")
    return MODEL_PATH


def draw_roi_polygons(frame: np.ndarray, landmarks, width: int, height: int) -> None:
    """Draws semi-transparent green overlays on forehead and cheek skin zones."""
    overlay = frame.copy()
    roi_groups = [FOREHEAD_IDX, LEFT_CHEEK_IDX, RIGHT_CHEEK_IDX]

    for indices in roi_groups:
        pts = np.array(
            [[int(landmarks[i].x * width), int(landmarks[i].y * height)] for i in indices],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [pts], color=(0, 220, 110))
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 140), thickness=1)

    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)


def main() -> None:
    print("Investigational Research Software - Not an FDA-Cleared Medical Device")
    model_file = ensure_model_downloaded()

    # Explicitly use CPU delegate to prevent Windows OpenGL/GPU dispatcher stalls
    delegate_enum = getattr(python.BaseOptions, "Delegate", None)
    if delegate_enum is not None:
        base_options = python.BaseOptions(
            model_asset_path=str(model_file),
            delegate=delegate_enum.CPU,
        )
    else:
        base_options = python.BaseOptions(model_asset_path=str(model_file))

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # CAP_DSHOW avoids slow DirectShow startup delays on Windows
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam (index 0). Check camera permissions or close other camera apps.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[INFO] Camera opened: {actual_w}x{actual_h} | Driver reported FPS: {reported_fps:.1f}")
    print("[INFO] Click the video window and press 'Q' to quit.")

    window_name = "Phase 0 - rPPG Camera & ROI Check"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

    frame_count = 0
    faces_detected = 0
    start_time = time.perf_counter()

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Failed to grab frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            result = landmarker.detect(mp_image)
            if frame_count == 0:
                print("[INFO] First frame processed! Video window is active.")

            frame_count += 1
            elapsed = time.perf_counter() - start_time
            measured_fps = frame_count / elapsed if elapsed > 0 else 0.0

            if result.face_landmarks:
                faces_detected += 1
                draw_roi_polygons(frame, result.face_landmarks[0], actual_w, actual_h)
                status_text = "FACE LOCKED (ROIs Active)"
                status_color = (0, 255, 140)
            else:
                status_text = "NO FACE DETECTED - Center your face"
                status_color = (0, 140, 255)

            cv2.rectangle(frame, (10, 10), (450, 85), (20, 20, 25), -1)
            cv2.putText(
                frame,
                f"Status: {status_text}",
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                status_color,
                2,
            )
            cv2.putText(
                frame,
                f"Measured FPS: {measured_fps:.1f} | Click window & press 'Q'",
                (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q") or key == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

    total_time = time.perf_counter() - start_time
    final_fps = frame_count / total_time if total_time > 0 else 0.0
    detection_rate = (faces_detected / frame_count * 100) if frame_count > 0 else 0.0

    print("\n--- PHASE 0 DIAGNOSTIC SUMMARY ---")
    print(f"Total Frames Captured : {frame_count}")
    print(f"True Measured FPS     : {final_fps:.2f} FPS")
    print(f"Face Detection Rate   : {detection_rate:.1f}%")
    print("----------------------------------")


if __name__ == "__main__":
    main()
