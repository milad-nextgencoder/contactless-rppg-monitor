"""
Versioned acquisition and analysis configuration for investigational optical sensing.
"""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class RPPGConfig:
    protocol_version: str = "1.0.0"
    min_reliable_sqi: float = 55.0
    max_gap_seconds: float = 0.25
    hrv_min_seconds: float = 30.0
    frequency_hrv_min_seconds: float = 300.0
    respiration_min_seconds: float = 30.0
    max_hr_change_bpm_per_second: float = 8.0
    # Camera settings
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    requested_fps: int = 30
    mirror_frame: bool = True
    studio_filter: bool = True  # Display only; never applied to measurement frames.

    # MediaPipe Face Landmarker model path
    face_model_path: Path = Path("models/face_landmarker.task")
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Facial skin Region of Interest (ROI) landmark indices (MediaPipe 468-point mesh)
    forehead_indices: List[int] = field(
        default_factory=lambda: [109, 10, 338, 297, 299, 337, 151, 108, 69, 67]
    )
    left_cheek_indices: List[int] = field(
        default_factory=lambda: [118, 119, 120, 47, 126, 209, 49, 129, 203, 205, 50, 117]
    )
    right_cheek_indices: List[int] = field(
        default_factory=lambda: [347, 348, 349, 277, 355, 429, 279, 358, 423, 425, 280, 346]
    )

    # Relative importance weights for combining skin zones
    roi_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "forehead": 0.45,
            "left_cheek": 0.275,
            "right_cheek": 0.275,
        }
    )

    # Pixel intensity bounds (0-255) to reject specular lamp glare and deep shadows
    min_valid_pixel_intensity: int = 15
    max_valid_pixel_intensity: int = 245
    min_valid_pixels_per_roi: int = 25

    # Signal Processing (used in Phases 2 & 3)
    target_fs: float = 30.0           # Uniform resampled frequency (Hz)
    window_seconds: float = 32.0      # Margin for 30-second PRV/respiration eligibility
    update_interval_sec: float = 0.5  # How often vitals recalculate
    hr_band_hz: Tuple[float, float] = (0.70, 3.00)    # 42 to 180 BPM
    resp_band_hz: Tuple[float, float] = (0.15, 0.40)  # 9 to 24 Breaths/min

    def __post_init__(self):
        if not isinstance(self.studio_filter, bool) or not isinstance(self.mirror_frame, bool):
            raise ValueError("Display switches must be booleans")
        for name in ("target_fs", "window_seconds", "update_interval_sec", "max_gap_seconds",
                     "hrv_min_seconds", "frequency_hrv_min_seconds", "respiration_min_seconds",
                     "max_hr_change_bpm_per_second"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for band in (self.hr_band_hz, self.resp_band_hz):
            if len(band) != 2 or not 0 < band[0] < band[1] < self.target_fs / 2:
                raise ValueError("Filter bands must lie strictly inside Nyquist")
        if not 0 <= self.min_reliable_sqi <= 100:
            raise ValueError("SQI threshold must be in [0,100]")
        if self.frequency_hrv_min_seconds < 300 or self.hrv_min_seconds < 30:
            raise ValueError("HRV minimums are 30 seconds (time) and 300 seconds (frequency)")
        if set(self.roi_weights) != {"forehead", "left_cheek", "right_cheek"}:
            raise ValueError("Exactly three named ROI weights required")
        if any(not math.isfinite(v) or v < 0 for v in self.roi_weights.values()) or sum(self.roi_weights.values()) <= 0:
            raise ValueError("ROI weights must be finite, nonnegative, with positive total")
        if not 0 <= self.min_valid_pixel_intensity < self.max_valid_pixel_intensity <= 255:
            raise ValueError("Invalid pixel bounds")
        if self.window_seconds < 5 or self.respiration_min_seconds < 30:
            raise ValueError("Minimum windows: 5 seconds acquisition and 30 seconds respiration")
        for name in ("frame_width", "frame_height", "requested_fps", "min_valid_pixels_per_roi"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("min_detection_confidence", "min_tracking_confidence"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0,1]")

    def to_dict(self):
        data = asdict(self)
        data["face_model_path"] = self.face_model_path.as_posix()
        return data

    def export_json(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @property
    def resolved_model_path(self) -> Path:
        """Resolve packaged relative assets independently of the process cwd."""
        return (Path(__file__).resolve().parents[1] / self.face_model_path).resolve()

    @classmethod
    def load_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("protocol_version") != "1.0.0":
            raise ValueError("Unsupported protocol version")
        if "face_model_path" in data:
            data["face_model_path"] = Path(data["face_model_path"])
        for key in ("hr_band_hz", "resp_band_hz"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)
