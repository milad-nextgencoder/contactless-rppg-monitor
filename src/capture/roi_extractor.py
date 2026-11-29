"""
Facial Skin ROI Extractor & Spatial RGB Averager.
Isolates forehead and cheek polygons using MediaPipe Face Landmarker,
filters out glare and shadow pixels, and computes clean RGB color signals.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.config import RPPGConfig
from src.capture.display_enhancer import draw_roi_overlay
from src.neural.me_rppg import crop_face_36x36_from_landmarks


@dataclass
class ROIExtractionResult:
    face_detected: bool
    mean_rgb: Optional[np.ndarray]          # Shape (3,) in [R, G, B] order
    roi_rgb_breakdown: Dict[str, np.ndarray]
    valid_pixel_count: int
    face_center_norm: Optional[Tuple[float, float]]
    motion_delta: float                     # Normalized frame-to-frame head movement
    annotated_frame: np.ndarray
    roi_polygons: List[np.ndarray] = field(default_factory=list)
    face_crop_36x36: Optional[np.ndarray] = None


class FacialROIExtractor:
    """Extracts clean spatial RGB means from forehead and cheek skin zones."""

    def __init__(self, config: RPPGConfig) -> None:
        self.config = config
        if not self.config.resolved_model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {self.config.face_model_path}. "
                "Run check_camera.py once first to download it."
            )

        delegate_enum = getattr(python.BaseOptions, "Delegate", None)
        if delegate_enum is not None:
            base_options = python.BaseOptions(
                model_asset_path=str(self.config.resolved_model_path),
                delegate=delegate_enum.CPU,
            )
        else:
            base_options = python.BaseOptions(
                model_asset_path=str(self.config.resolved_model_path)
            )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._prev_face_center: Optional[Tuple[float, float]] = None

    def _compute_polygon_rgb(
        self,
        rgb_frame: np.ndarray,
        polygon_pts: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], int]:
        """
        Extracts glare-free and shadow-free spatial mean [R, G, B] inside a polygon.
        """
        h, w, _ = rgb_frame.shape
        x, y, bw, bh = cv2.boundingRect(polygon_pts)
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)

        if x2 <= x1 or y2 <= y1:
            return None, 0

        # Crop to bounding box first for ~15x faster mask computation
        crop_rgb = rgb_frame[y1:y2, x1:x2]
        shifted_pts = polygon_pts - np.array([x1, y1], dtype=np.int32)

        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.fillPoly(mask, [shifted_pts], 255)

        skin_pixels = crop_rgb[mask == 255]
        if skin_pixels.shape[0] < self.config.min_valid_pixels_per_roi:
            return None, 0

        min_v = self.config.min_valid_pixel_intensity
        max_v = self.config.max_valid_pixel_intensity

        valid_mask = (
            (skin_pixels[:, 0] > min_v) & (skin_pixels[:, 0] < max_v)
            & (skin_pixels[:, 1] > min_v) & (skin_pixels[:, 1] < max_v)
            & (skin_pixels[:, 2] > min_v) & (skin_pixels[:, 2] < max_v)
        )
        clean_pixels = skin_pixels[valid_mask]

        if clean_pixels.shape[0] < self.config.min_valid_pixels_per_roi:
            soft_low = max(1, min_v - 10)
            soft_high = min(254, max_v + 10)
            luma = 0.299 * skin_pixels[:, 0] + 0.587 * skin_pixels[:, 1] + 0.114 * skin_pixels[:, 2]
            soft_mask = (
                (luma > soft_low)
                & (luma < soft_high)
                & (skin_pixels[:, 1] > soft_low)
                & (skin_pixels[:, 1] < soft_high)
            )
            soft_pixels = skin_pixels[soft_mask]
            if soft_pixels.shape[0] >= self.config.min_valid_pixels_per_roi:
                clean_pixels = soft_pixels

        count = int(clean_pixels.shape[0])
        if count < self.config.min_valid_pixels_per_roi:
            return None, count

        mean_rgb = np.mean(clean_pixels, axis=0, dtype=np.float64)
        return mean_rgb, count

    def process_frame(self, bgr_frame: np.ndarray, draw_overlay: bool = True) -> ROIExtractionResult:
        """
        Detects facial landmarks, extracts RGB values from skin ROIs, and tracks head motion.
        """
        h, w, _ = bgr_frame.shape
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        detection = self._landmarker.detect(mp_image)
        annotated = bgr_frame.copy()

        if not detection.face_landmarks:
            self._prev_face_center = None
            return ROIExtractionResult(
                face_detected=False,
                mean_rgb=None,
                roi_rgb_breakdown={},
                valid_pixel_count=0,
                face_center_norm=None,
                motion_delta=0.0,
                annotated_frame=annotated,
            )

        landmarks = detection.face_landmarks[0]
        face_crop_36x36 = crop_face_36x36_from_landmarks(rgb_frame, landmarks)

        # Track nose tip (landmark 1) for normalized frame-to-frame head motion
        nose = landmarks[1]
        curr_center = (float(nose.x), float(nose.y))
        if self._prev_face_center is not None:
            dx = curr_center[0] - self._prev_face_center[0]
            dy = curr_center[1] - self._prev_face_center[1]
            motion_delta = float(np.hypot(dx, dy))
        else:
            motion_delta = 0.0
        self._prev_face_center = curr_center

        roi_definitions: Dict[str, List[int]] = {
            "forehead": self.config.forehead_indices,
            "left_cheek": self.config.left_cheek_indices,
            "right_cheek": self.config.right_cheek_indices,
        }

        roi_rgb_breakdown: Dict[str, np.ndarray] = {}
        polygons_to_draw: List[np.ndarray] = []
        total_valid_pixels = 0

        for roi_name, indices in roi_definitions.items():
            pts = np.array(
                [
                    [
                        int(np.clip(landmarks[idx].x * w, 0, w - 1)),
                        int(np.clip(landmarks[idx].y * h, 0, h - 1)),
                    ]
                    for idx in indices
                ],
                dtype=np.int32,
            )
            polygons_to_draw.append(pts)

            roi_mean, px_count = self._compute_polygon_rgb(rgb_frame, pts)
            total_valid_pixels += px_count
            if roi_mean is not None:
                roi_rgb_breakdown[roi_name] = roi_mean

        if draw_overlay and polygons_to_draw:
            annotated = draw_roi_overlay(annotated, polygons_to_draw)

        if not roi_rgb_breakdown:
            return ROIExtractionResult(
                face_detected=True,
                mean_rgb=None,
                roi_rgb_breakdown={},
                valid_pixel_count=total_valid_pixels,
                face_center_norm=curr_center,
                motion_delta=motion_delta,
                annotated_frame=annotated,
                roi_polygons=polygons_to_draw,
                face_crop_36x36=face_crop_36x36,
            )

        # Combine visible ROIs using normalized weights
        weighted_sum = np.zeros(3, dtype=np.float64)
        weight_total = 0.0
        for roi_name, rgb_val in roi_rgb_breakdown.items():
            weight = self.config.roi_weights.get(roi_name, 1.0)
            weighted_sum += rgb_val * weight
            weight_total += weight

        # Aggregate retained only for legacy previews/face presence. The dashboard
        # independently projects each ROI and fuses by window SNR in dsp/fusion.py.
        combined_rgb = (weighted_sum / weight_total if weight_total > 0
                        else np.mean(list(roi_rgb_breakdown.values()), axis=0))

        return ROIExtractionResult(
            face_detected=True,
            mean_rgb=combined_rgb,
            roi_rgb_breakdown=roi_rgb_breakdown,
            valid_pixel_count=total_valid_pixels,
            face_center_norm=curr_center,
            motion_delta=motion_delta,
            annotated_frame=annotated,
            roi_polygons=polygons_to_draw,
            face_crop_36x36=face_crop_36x36,
        )

    def close(self) -> None:
        """Releases MediaPipe resources cleanly."""
        self._landmarker.close()