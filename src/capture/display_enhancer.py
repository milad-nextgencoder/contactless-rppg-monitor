"""Display-only enhancement. Never feed this module's output to optical analysis.

All methods return independently owned uint8 BGR images. Timing is measured per
call; the 8 ms target is hardware-dependent and excludes face tracking/JPEG.
"""
from collections.abc import Sequence
from time import perf_counter

import cv2
import numpy as np


class DisplayEnhancer:
    """Gentle luminance lift, edge-aware denoising and luminance-only clarity."""

    def __init__(self, working_width: int = 256) -> None:
        if working_width < 32:
            raise ValueError("working_width must be at least 32")
        self.working_width = working_width
        self._clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        self._gamma = 1.0
        self.last_ms = 0.0

    def enhance(self, frame: np.ndarray, enabled: bool = True) -> np.ndarray:
        """Return a fresh display image; leave even read-only input unchanged."""
        start = perf_counter()
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 2:
            raise ValueError("Expected a nonempty uint8 HxWx3 BGR image")
        if not enabled:
            self.last_ms = (perf_counter() - start) * 1000
            return frame.copy()

        h, w = frame.shape[:2]
        scale = min(1.0, self.working_width / w)
        size = (max(2, round(w * scale)), max(2, round(h * scale)))
        small_bgr = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        luminance, a, b = cv2.split(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB))
        target = float(np.clip(0.78 + 0.22 * float(luminance.mean()) / 105, 0.78, 1.0))
        self._gamma += 0.12 * (target - self._gamma)
        lut = np.rint(255 * (np.arange(256) / 255) ** self._gamma).astype(np.uint8)
        lifted = cv2.LUT(luminance, lut)
        local = cv2.addWeighted(lifted, 0.75, self._clahe.apply(lifted), 0.25, 0)
        soft = cv2.bilateralFilter(local, 5, 18, 3)
        blurred = cv2.GaussianBlur(soft, (0, 0), 1.2)
        clear = cv2.addWeighted(soft, 1.16, blurred, -0.16, 0)
        enhanced_small = cv2.cvtColor(cv2.merge((clear, a, b)), cv2.COLOR_LAB2BGR)
        # A full-resolution dry branch preserves fine edges. The wet branch
        # carries LAB tone correction and denoising at a bounded CPU cost.
        wet = cv2.resize(enhanced_small, (w, h), interpolation=cv2.INTER_LINEAR)
        result = cv2.addWeighted(frame, 0.52, wet, 0.48, 0)
        self.last_ms = (perf_counter() - start) * 1000
        return result


def draw_roi_overlay(frame: np.ndarray, polygons: Sequence[np.ndarray]) -> np.ndarray:
    """Thin translucent AA outlines and corner brackets, on a fresh display copy."""
    output = frame.copy()
    overlay = output.copy()
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
        if len(points) < 3:
            continue
        cv2.polylines(overlay, [points], True, (185, 165, 105), 1, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(points)
        length = max(3, min(8, w // 6, h // 6))
        for cx, cy, sx, sy in ((x,y,1,1),(x+w-1,y,-1,1),(x,y+h-1,1,-1),(x+w-1,y+h-1,-1,-1)):
            cv2.line(overlay, (cx,cy), (cx+sx*length,cy), (215, 198, 145), 1, cv2.LINE_AA)
            cv2.line(overlay, (cx,cy), (cx,cy+sy*length), (215, 198, 145), 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.65, output, 0.35, 0)


def render_display(frame: np.ndarray, polygons: Sequence[np.ndarray], enhancer: DisplayEnhancer,
                   enabled: bool = True, mirror: bool = True) -> np.ndarray:
    """Isolated display branch; mirror after enhancement/overlay to align geometry."""
    display = draw_roi_overlay(enhancer.enhance(frame, enabled), polygons)
    return cv2.flip(display, 1) if mirror else display
