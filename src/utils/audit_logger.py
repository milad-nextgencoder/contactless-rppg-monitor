"""In-memory session audit, exported explicitly. Caller owns synchronization."""
import csv
import hashlib
import io
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from uuid import uuid4
from pathlib import Path

DISCLAIMER = "Investigational Research Software — Not an FDA-Cleared Medical Device"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class AuditLogger:
    def __init__(self, config):
        protocol = config.to_dict()
        root = Path(__file__).resolve().parents[2]
        files = sorted((root/"src").rglob("*.py")) + [root/"app.py", root/"src/ui/dashboard.html"]
        hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        model = config.resolved_model_path
        self.metadata = dict(session_id=str(uuid4()), started_utc=utc_now(), disclaimer=DISCLAIMER,
                             protocol=protocol, protocol_version=config.protocol_version,
                             protocol_sha256=hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
                             python=platform.python_version(), platform=platform.platform(), source_sha256=hashes,
                             model_sha256=hashlib.sha256(model.read_bytes()).hexdigest() if model.exists() else None,
                             packages={p: version(p) for p in ("numpy", "scipy", "opencv-python", "mediapipe")})
        self.rows = []
        self.accepted_windows = 0
        self.events = []
        self.frame_skips = 0
        self.capture_failures = 0

    def record(self, telemetry):
        row = {k: v for k,v in telemetry.items() if not isinstance(v, (list, dict))}
        for name, weight in telemetry.get("roi_weights", {}).items():
            row[f"{name}_weight"] = weight
        for name, diagnostic in telemetry.get("roi_diagnostics", {}).items():
            for key in ("snr_db", "motion_score", "lighting_score", "is_reliable"):
                row[f"{name}_{key}"] = diagnostic[key]
        row["utc_timestamp"] = utc_now()
        self.rows.append(row)
        self.accepted_windows += int(bool(telemetry.get("ready", False)))

    def report(self):
        return dict(metadata=self.metadata, exported_utc=utc_now(),
                    processed_windows=len(self.rows),
                    sqi_rejection_count=sum(not r.get("is_reliable", False) for r in self.rows),
                    unavailable_window_count=sum(not r.get("ready", False) for r in self.rows),
                    skipped_capture_frames=self.frame_skips, capture_read_failures=self.capture_failures,
                    events=self.events, telemetry=self.rows)

    def csv(self):
        stream = io.StringIO(newline="")
        keys = sorted({k for row in self.rows for k in row}) or ["utc_timestamp", "bpm"]
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(self.rows)
        return stream.getvalue()
