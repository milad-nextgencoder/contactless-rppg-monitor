"""PulseVision investigational localhost dashboard using the standard HTTP server."""

import json
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from src.capture.roi_extractor import FacialROIExtractor
from src.capture.webcam import WebcamStream
from src.capture.display_enhancer import DisplayEnhancer, render_display
from src.config import RPPGConfig
from src.dsp.resampler import resample_rgb_series, resample_scalar_series
from src.dsp.pipeline import WindowAnalyzer, empty_telemetry
from src.utils.audit_logger import AuditLogger, utc_now, DISCLAIMER
from src.utils.pdf_report import generate_clinical_pdf
from benchmarks.clinical_metrics import clinical_metrics

DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "src/ui/dashboard.html"


class RPPGSharedState:
    """Thread-safe state bridge between the real-time DSP loop and HTTP clients."""

    def __init__(self, config=None) -> None:
        self.lock = threading.Lock()
        self.config = config or RPPGConfig()
        self.mode = "POS"
        self.studio_filter = self.config.studio_filter
        self.display_ms = 0.0
        self.reset_requested = False
        placeholder = np.full((360,640,3), (22,18,12), np.uint8)
        cv2.putText(placeholder, "Camera inactive / awaiting frames", (50,180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (190,210,210), 1, cv2.LINE_AA)
        self.latest_jpeg = cv2.imencode(".jpg", placeholder)[1].tobytes()
        self.telemetry = empty_telemetry()
        self.audit = AuditLogger(self.config)
        self.sequence = 0
        self.started = time.perf_counter()

    def publish(self, data):
        with self.lock:
            if self.reset_requested or data.get("mode") != self.mode:
                return  # Discard a window completed concurrently with a control change.
            self.sequence += 1
            data["sequence"] = self.sequence
            data["elapsed_seconds"] = time.perf_counter() - self.started
            data["studio_filter"] = self.studio_filter
            data["display_enhancement_ms"] = self.display_ms
            self.telemetry = data
            self.audit.record(data)


STATE = RPPGSharedState()


def processing_worker(stop_event: threading.Event) -> None:
    config = STATE.config
    stream = WebcamStream(config.camera_index, config.frame_width, config.frame_height,
                          config.requested_fps, config.mirror_frame)
    extractor = None
    neural_engine = None
    try:
        from src.neural.me_rppg import MERPPGEngine
        neural_engine = MERPPGEngine()
    except Exception as exc:
        print(f"[WARN] ME-rPPG unavailable, running classical-only: {exc}")

    STATE.started = time.perf_counter()
    analyzer = WindowAnalyzer(config)
    enhancer = DisplayEnhancer()
    samples = deque()
    neural_samples = deque()
    last_id, last_update, last_ts = 0, 0.0, None
    last_neural_ts, last_neural_ms = None, None
    prior_mode = STATE.mode
    count = 0
    buffer_resets = 0
    reset_reason = "Starting acquisition"

    def _reset_neural():
        nonlocal last_neural_ts
        neural_samples.clear()
        last_neural_ts = None
        if neural_engine is not None:
            neural_engine.reset()

    try:
        stream.start()
        with STATE.lock:
            STATE.audit.metadata["camera_settings"] = getattr(stream, "settings", {})
        extractor = FacialROIExtractor(config)
        while not stop_event.is_set():
            frame_id, ts, frame = stream.read()
            if frame is None or frame_id == last_id:
                if time.perf_counter() - (last_ts or STATE.started) > 2:
                    with STATE.lock:
                        STATE.telemetry = empty_telemetry(STATE.mode, "Camera stalled; estimates unavailable")
                    samples.clear()
                    _reset_neural()
                    analyzer.engine.reset_baseline()
                stop_event.wait(0.005)
                continue
            with STATE.lock:
                STATE.audit.frame_skips += max(0, frame_id - last_id - 1)
                STATE.audit.capture_failures = stream.read_failures
                mode = STATE.mode
                studio_filter = STATE.studio_filter
                reset = STATE.reset_requested or mode != prior_mode
                STATE.reset_requested = False
            if reset or (last_ts is not None and ts - last_ts > config.max_gap_seconds):
                buffer_resets += 1
                reset_reason = "Acquisition reset" if reset else "Frame gap exceeded protocol limit"
                samples.clear()
                _reset_neural()
                analyzer.engine.reset_baseline()
            prior_mode, last_id, last_ts = mode, frame_id, ts
            count += 1
            # Measurement sees the original camera array before any display work.
            result = extractor.process_frame(frame, draw_overlay=False)
            display = render_display(frame, getattr(result, "roi_polygons", []), enhancer,
                                     studio_filter, config.mirror_frame)
            ok, jpeg = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok:
                with STATE.lock:
                    STATE.latest_jpeg = jpeg.tobytes()
                    STATE.display_ms = enhancer.last_ms

            classical_locked = result.face_detected and result.mean_rgb is not None
            face_crop = getattr(result, "face_crop_36", None)
            neural_locked = result.face_detected and face_crop is not None and neural_engine is not None
            locked = classical_locked or (mode == "DUAL" and neural_locked)

            # Enforce gap budget independently for classical and neural buffers
            if samples and ts - samples[-1][0] > config.max_gap_seconds:
                samples.clear()
                analyzer.engine.reset_baseline()
                buffer_resets += 1
                reset_reason = "Valid skin tracking interrupted beyond gap limit"
            if neural_samples and ts - neural_samples[-1][0] > config.max_gap_seconds:
                _reset_neural()

            if classical_locked:
                samples.append((ts, result.roi_rgb_breakdown, result.motion_delta))
                while samples and ts - samples[0][0] > config.window_seconds:
                    samples.popleft()

            if neural_locked:
                dt = (ts - last_neural_ts) if last_neural_ts is not None else (1.0 / config.target_fs)
                step_res = neural_engine.step(face_crop, dt=dt)
                last_neural_ts = ts
                last_neural_ms = step_res.inference_ms
                neural_samples.append((ts, step_res.bvp_sample))
                while neural_samples and ts - neural_samples[0][0] > config.window_seconds:
                    neural_samples.popleft()

            if not locked:
                with STATE.lock:
                    STATE.telemetry = empty_telemetry(mode, "Face or valid skin ROI lost")

            if ts - last_update < config.update_interval_sec:
                continue
            elapsed = ts - last_update if last_update else config.update_interval_sec
            last_update = ts
            data = empty_telemetry(mode)

            classical_buf_s = samples[-1][0] - samples[0][0] if len(samples) > 1 else 0.0
            neural_buf_s = neural_samples[-1][0] - neural_samples[0][0] if len(neural_samples) > 1 else 0.0
            buffer_seconds = max(classical_buf_s, neural_buf_s) if mode == "DUAL" else classical_buf_s

            if not locked:
                data["guidance"] = "Face or valid skin ROI lost — center your face in even lighting"
            else:
                data["guidance"] = f"Collecting signal: {buffer_seconds:.1f} / 4.5 seconds for pulse analysis; 30 seconds for variability"

            if locked and buffer_seconds >= 4.5:
                traces = {}
                if classical_buf_s >= 4.5:
                    for name in config.roi_weights:
                        if all(name in row[1] for row in samples):
                            _, traces[name] = resample_rgb_series(
                                [r[0] for r in samples],
                                [r[1][name] for r in samples],
                                config.target_fs,
                            )
                neural_trace = None
                if neural_buf_s >= 4.5:
                    _, neural_trace = resample_scalar_series(
                        [r[0] for r in neural_samples],
                        [r[1] for r in neural_samples],
                        config.target_fs,
                    )
                if neural_trace is not None:
                    data = analyzer.analyze(traces, mode, [r[2] for r in samples], elapsed, neural_trace)
                else:
                    data = analyzer.analyze(traces, mode, [r[2] for r in samples], elapsed)
                data["neural_inference_ms"] = last_neural_ms

            window_start = None
            if samples:
                window_start = samples[0][0] - STATE.started
            elif mode == "DUAL" and neural_samples:
                window_start = neural_samples[0][0] - STATE.started

            data.update(
                buffer_seconds=buffer_seconds, buffer_resets=buffer_resets,
                last_reset_reason=reset_reason,
                window_start_seconds=window_start,
                window_end_seconds=ts - STATE.started,
                face_detected=locked, fps=count / max(0.001, time.perf_counter() - STATE.started),
            )
            STATE.publish(data)
    except Exception as exc:
        with STATE.lock:
            STATE.telemetry = empty_telemetry(STATE.mode, f"Acquisition stopped: {type(exc).__name__}: {exc}")
            STATE.audit.events.append(dict(utc=utc_now(), event="worker_error", detail=str(exc)))
        print(f"[ERROR] Acquisition stopped: {exc}")
    finally:
        if extractor is not None:
            extractor.close()
        stream.stop()

class DashboardHTTPServer(ThreadingHTTPServer):
    """Loopback HTTP server whose long-lived MJPEG workers stop on close."""
    daemon_threads = True

    def __init__(self, *args, **kwargs):
        self.stopping = threading.Event()
        super().__init__(*args, **kwargs)

    def server_close(self):
        self.stopping.set()
        super().server_close()


class DashboardHTTPHandler(BaseHTTPRequestHandler):
    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(5.0)

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep terminal output clean

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            html_bytes = DASHBOARD_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
        elif self.path == "/api/telemetry":
            with STATE.lock:
                pairs = [e for e in STATE.audit.events if e.get("action") == "add_reference"]
                data = dict(STATE.telemetry)
                data["session_windows"] = len(STATE.audit.rows)
                data["accepted_windows"] = STATE.audit.accepted_windows
                data["session_elapsed_seconds"] = time.perf_counter()-STATE.started
                data["buffer_seconds"] = data.get("buffer_seconds", 0.0)
                data["window_seconds"] = STATE.config.window_seconds
                data["studio_filter"] = STATE.studio_filter
                data["display_enhancement_ms"] = STATE.display_ms
                data["camera_settings"] = STATE.audit.metadata.get("camera_settings", {})
                data["reference_metrics"] = clinical_metrics([e["estimate_bpm"] for e in pairs], [e["reference_bpm"] for e in pairs])
                payload = json.dumps(data, allow_nan=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path in ("/api/export/audit", "/api/export/csv"):
            with STATE.lock:
                audit = self.path.endswith("audit")
                payload = (json.dumps(STATE.audit.report(), indent=2, allow_nan=False) if audit else STATE.audit.csv()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if audit else "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="pulsevision-audit.json"' if audit else 'attachment; filename="pulsevision-session.csv"')
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/api/export/pdf":
            with STATE.lock:
                report = STATE.audit.report()
                latest_telemetry = dict(STATE.telemetry)
                elapsed = time.perf_counter() - STATE.started
                pairs = [e for e in STATE.audit.events if e.get("action") == "add_reference"]
                ref_metrics = clinical_metrics(
                    [e["estimate_bpm"] for e in pairs],
                    [e["reference_bpm"] for e in pairs],
                )
            payload = generate_clinical_pdf(
                report=report,
                latest_telemetry=latest_telemetry,
                session_elapsed_seconds=elapsed,
                reference_metrics=ref_metrics,
            )
            stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="pulsevision-clinical-audit-report-{stamp}.pdf"',
            )
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/video_feed":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while not getattr(self.server, "stopping", threading.Event()).is_set():
                    with STATE.lock:
                        jpg = STATE.latest_jpeg
                    if jpg:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.033)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/api/control":
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4096:
                    raise ValueError("Request must contain 1..4096 bytes")
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Expected JSON object")
                action = body.get("action")
                if action not in ("set_mode", "reset_baseline", "add_reference", "set_filter", "add_bookmark") or (action == "set_mode" and body.get("mode") not in ("POS", "CHROM", "GREEN", "DUAL")):
                    raise ValueError("Invalid control action or algorithm")
                if action == "set_filter" and not isinstance(body.get("enabled"), bool):
                    raise ValueError("Filter enabled must be a JSON boolean")
                if action == "add_reference" and (not isinstance(body.get("bpm"), (int,float)) or not 40 <= body["bpm"] <= 200):
                    raise ValueError("Reference must be 40..200 BPM")
                if action == "add_bookmark" and (not isinstance(body.get("label"), str) or not body["label"].strip() or len(body["label"].strip()) > 60):
                    raise ValueError("Bookmark label must be a non-empty string up to 60 chars")
            except (ValueError, UnicodeError) as exc:
                payload = json.dumps({"error": str(exc)}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            with STATE.lock:
                if action == "set_filter":
                    STATE.studio_filter = body["enabled"]
                    STATE.audit.events.append(dict(utc_timestamp=utc_now(), action=action, enabled=STATE.studio_filter))
                elif action == "add_bookmark":
                    label = body["label"].strip()
                    STATE.audit.events.append(dict(
                        utc_timestamp=utc_now(),
                        action=action,
                        label=label,
                        sequence=STATE.telemetry.get("sequence"),
                        bpm=STATE.telemetry.get("bpm"),
                        mode=STATE.telemetry.get("mode", STATE.mode),
                    ))
                elif action == "add_reference":
                    seq = body.get("sequence")
                    if not STATE.telemetry.get("ready") or seq != STATE.telemetry.get("sequence") or any(e.get("sequence") == seq for e in STATE.audit.events if e.get("action") == "add_reference"):
                        payload = b'{"error":"Reference pair is stale, duplicate, or signal unavailable"}'
                        self.send_response(409)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    STATE.audit.events.append(dict(utc_timestamp=utc_now(), action=action, sequence=seq,
                                                   estimate_bpm=STATE.telemetry["bpm"], reference_bpm=body["bpm"], mode=STATE.telemetry["mode"]))
                else:
                    if action == "set_mode":
                        STATE.mode = body["mode"]
                    STATE.reset_requested = True
                    STATE.telemetry = empty_telemetry(STATE.mode, "Acquisition reset requested")
                    STATE.audit.events.append(dict(utc_timestamp=utc_now(), action=action, mode=STATE.mode))
            resp = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
        else:
            self.send_error(404)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=DISCLAIMER)
    parser.add_argument("--protocol", default=str(Path(__file__).resolve().parent / "configs/default_protocol.json"))
    parser.add_argument("--headless", action="store_true", help="Serve without camera or browser")
    parser.add_argument("--smoke-test", action="store_true", help="Run a headless HTTP round trip and exit")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--run-seconds", type=float, default=None, help="Stop automatically after a bounded integration run")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or (args.run_seconds is not None and (not np.isfinite(args.run_seconds) or args.run_seconds <= 0)):
        parser.error("Invalid port or run duration")
    global STATE
    STATE = RPPGSharedState(RPPGConfig.load_json(args.protocol))
    print(DISCLAIMER)
    if args.smoke_test:
        import urllib.request
        server = DashboardHTTPServer(("127.0.0.1", 0), DashboardHTTPHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/telemetry") as response:
                assert json.load(response)["ready"] is False
            print("Headless HTTP smoke check passed")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        return
    if not DASHBOARD_HTML_PATH.exists():
        raise FileNotFoundError(f"Dashboard template missing at {DASHBOARD_HTML_PATH}")

    # Bind before opening camera hardware, so a port collision cannot orphan it.
    server = DashboardHTTPServer(("127.0.0.1", args.port), DashboardHTTPHandler)
    stop_event = threading.Event()
    worker = threading.Thread(target=processing_worker, args=(stop_event,), daemon=True)
    if not args.headless:
        worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"[INFO] PulseVision AI Dashboard live at {url}", flush=True)
    print("[INFO] Press Ctrl+C in this terminal to stop the server.", flush=True)
    if not args.headless and not args.no_browser:
        webbrowser.open(url)
    timer = None
    if args.run_seconds is not None:
        timer = threading.Timer(args.run_seconds, server.shutdown)
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down PulseVision AI...")
    finally:
        if timer:
            timer.cancel()
        stop_event.set()
        server.server_close()
        if worker.is_alive():
            worker.join(timeout=3.0)


if __name__ == "__main__":
    main()
