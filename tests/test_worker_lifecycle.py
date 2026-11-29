"""Headless acquisition lifecycle checks; no physical camera required."""
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import app
from src.dsp.pipeline import empty_telemetry


class TestWorkerLifecycle(unittest.TestCase):
    def test_face_loss_clears_current_estimates_and_closes_devices(self):
        app.STATE=app.RPPGSharedState()
        stop=threading.Event()
        base=time.perf_counter()
        frame=np.zeros((20,20,3),np.uint8)
        class Stream:
            read_failures=0
            stopped=False
            i=0
            def start(self): return self
            def stop(self): self.stopped=True
            def read(self):
                self.i+=1
                if self.i > 180: stop.set()
                return self.i,base+self.i/30,frame
        stream=Stream()
        class Extractor:
            closed=False
            def process_frame(self, frame, draw_overlay=False):
                face=stream.i < 175
                return SimpleNamespace(face_detected=face,mean_rgb=np.array([140,110,95]) if face else None,
                                       roi_rgb_breakdown={"forehead":np.array([140,110,95])} if face else {},
                                       motion_delta=0.001,annotated_frame=frame)
            def close(self): self.closed=True
        extractor=Extractor()
        class Analyzer:
            engine=SimpleNamespace(reset_baseline=lambda:None)
            def analyze(self,*args):
                return dict(empty_telemetry(),bpm=72,ready=True,is_reliable=True)
        with patch.object(app,"WebcamStream",return_value=stream), patch.object(app,"FacialROIExtractor",return_value=extractor), patch.object(app,"WindowAnalyzer",return_value=Analyzer()):
            app.processing_worker(stop)
        self.assertFalse(app.STATE.telemetry["ready"])
        self.assertIsNone(app.STATE.telemetry["bpm"])
        self.assertTrue(any(row["ready"] for row in app.STATE.audit.rows))
        self.assertTrue(stream.stopped)
        self.assertTrue(extractor.closed)

    def test_failed_camera_exposes_error_and_releases(self):
        app.STATE=app.RPPGSharedState()
        stream=SimpleNamespace(start=lambda:(_ for _ in ()).throw(RuntimeError("camera unavailable")),stop=lambda:None)
        with patch.object(app,"WebcamStream",return_value=stream),patch("builtins.print"):
            app.processing_worker(threading.Event())
        self.assertIn("camera unavailable",app.STATE.telemetry["guidance"])
        self.assertEqual(app.STATE.audit.events[-1]["event"],"worker_error")

    def test_old_mode_window_cannot_overwrite_control_change(self):
        state=app.RPPGSharedState()
        state.mode="CHROM"
        state.publish(dict(empty_telemetry("POS"),ready=True,bpm=72))
        self.assertEqual(state.sequence,0)
