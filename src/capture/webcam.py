"""
Threaded Webcam Capture Module.
Grabs frames continuously in a background thread and attaches high-precision
monotonic timestamps so downstream signal processing has accurate timing.
"""

import sys
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class WebcamStream:
    """Thread-safe webcam reader with high-precision frame timestamps."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.requested_fps = fps
        self.mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_timestamp: float = 0.0
        self._frame_id: int = 0
        self.read_failures: int = 0
        self.settings: dict = {}
        self._backend = "DEFAULT"
        self.actual_width: int = width
        self.actual_height: int = height

    def start(self) -> "WebcamStream":
        """Opens the camera device and starts the background capture thread."""
        if self._running:
            return self

        if sys.platform == "win32":
            self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            self._backend = "DSHOW"
            if not self._cap.isOpened():
                self._cap.release()
                self._cap = cv2.VideoCapture(self.camera_index)
                self._backend = "DEFAULT"
        else:
            self._cap = cv2.VideoCapture(self.camera_index)

        if not self._cap or not self._cap.isOpened():
            if self._cap is not None:
                self._cap.release()
            raise RuntimeError(
                f"Unable to open webcam at index {self.camera_index}. "
                "Verify camera permissions and ensure no other app is using it."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.requested_fps)
        self.settings["buffer_size_requested"] = bool(self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1))
        self._settle_camera_controls()

        self.actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.settings.update(width=self.actual_width, height=self.actual_height,
                             requested_fps=self.requested_fps)

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def _settle_camera_controls(self) -> None:
        """DSHOW auto settle then current-value lock; preserve unknown backends.

        DSHOW uses 1/0 for auto/manual, not V4L2's fractional values. Startup
        frames are discarded before any measurement timestamp is published.
        A successful set/readback is driver evidence, not a stability guarantee.
        """
        self.settings["backend"] = self._backend
        self.settings["warmup_frames"] = 0
        controls = (("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, cv2.CAP_PROP_EXPOSURE),
                    ("auto_white_balance", cv2.CAP_PROP_AUTO_WB, cv2.CAP_PROP_WB_TEMPERATURE))
        for name, prop, _ in controls:
            enabled = bool(self._cap.set(prop, 1)) if self._backend == "DSHOW" else False
            self.settings[name] = dict(requested=1 if self._backend == "DSHOW" else None,
                                       set_returned=enabled, locked=False,
                                       strategy="auto settle then attempt lock" if enabled else "driver state preserved")
        if any(self.settings[name]["set_returned"] for name, _, _ in controls):
            for _ in range(45):
                ok, _frame = self._cap.read()
                if not ok:
                    self.read_failures += 1
                    break
                self.settings["warmup_frames"] += 1
        for name, prop, manual_prop in controls:
            record = self.settings[name]
            value = float(self._cap.get(manual_prop))
            plausible = np.isfinite(value) and ((-20 <= value < 0 and value != -1) if name == "auto_exposure" else (2000 <= value <= 10000))
            if record["set_returned"] and plausible and self.settings["warmup_frames"] == 45:
                locked = bool(self._cap.set(prop, 0))
                # White balance mode changes may restore a driver default; retain
                # the settled temperature explicitly. Exposure uses current value.
                locked = bool(self._cap.set(manual_prop, value)) and locked
                if not locked:
                    self._cap.set(prop, 1)
                record.update(locked=locked, settled_value=value,
                              strategy="current-value lock attempted" if locked else "auto fallback")
            readback = float(self._cap.get(prop))
            record["readback"] = readback if np.isfinite(readback) else None

    def _capture_loop(self) -> None:
        """Continuously reads frames from the camera driver."""
        while self._running and self._cap is not None:
            ret, frame = self._cap.read()
            if not ret:
                self.read_failures += 1
                time.sleep(0.005)
                continue

            timestamp = time.perf_counter()
            # Preserve camera-delivered pixels. Mirroring is a display operation.

            with self._lock:
                self._latest_frame = frame
                self._latest_timestamp = timestamp
                self._frame_id += 1

    def read(self) -> Tuple[int, float, Optional[np.ndarray]]:
        """
        Returns the most recent frame safely.

        Returns:
            Tuple of (frame_id, timestamp_sec, bgr_frame_copy_or_None)
        """
        with self._lock:
            if self._latest_frame is None:
                return 0, 0.0, None
            return self._frame_id, self._latest_timestamp, self._latest_frame.copy()

    def stop(self) -> None:
        """Stops the capture thread and releases the camera hardware."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
