"""Display quality and raw measurement isolation, with deterministic image fixtures."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src.capture.display_enhancer import DisplayEnhancer, draw_roi_overlay, render_display
from src.capture.roi_extractor import FacialROIExtractor
from src.capture.webcam import WebcamStream
from src.config import RPPGConfig


class TestDisplayEnhancer(unittest.TestCase):
    def setUp(self):
        self.enhancer = DisplayEnhancer()

    def test_dim_luminance_lift_and_highlight_protection(self):
        frame = np.full((240,320,3), 48, np.uint8)
        frame[30:90,30:90] = 240
        original = frame.copy()
        for _ in range(20):
            result = self.enhancer.enhance(frame)
        self.assertGreater(result[120:,120:].mean(), 51)
        self.assertLessEqual(float(result[35:85,35:85].mean()), 245)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(frame, original)
        self.assertFalse(np.shares_memory(frame, result))

    def test_noise_smoothing_preserves_large_edges(self):
        rng = np.random.default_rng(13)
        clean = np.full((480,640,3),100.0)
        clean[:,320:] = 180
        frame = np.clip(clean + rng.normal(0,8,clean.shape),0,255).astype(np.uint8)
        result = self.enhancer.enhance(frame)
        self.assertLess(result[100:300,80:220].std(), frame[100:300,80:220].std()*0.85)
        contrast = float(result[:,330:350].mean()-result[:,290:310].mean())
        self.assertGreater(contrast, 60)

    def test_skin_hue_stability_and_readonly_input(self):
        frame = np.full((240,320,3),(70,100,150),np.uint8)
        frame.setflags(write=False)
        result = self.enhancer.enhance(frame)
        before = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        after = cv2.cvtColor(result,cv2.COLOR_BGR2HSV)
        self.assertLess(abs(float(before[:,:,0].mean())-float(after[:,:,0].mean())),3)

    def test_disabled_is_exact_copy_and_overlay_is_separate(self):
        frame = np.random.default_rng(4).integers(0,256,(100,120,3),dtype=np.uint8)
        disabled = self.enhancer.enhance(frame, False)
        np.testing.assert_array_equal(disabled,frame)
        self.assertFalse(np.shares_memory(disabled,frame))
        polygon = np.array([[20,20],[80,20],[80,80],[20,80]])
        overlaid = draw_roi_overlay(frame,[polygon])
        self.assertFalse(np.array_equal(overlaid,frame))
        np.testing.assert_array_equal(overlaid[45:55,45:55],frame[45:55,45:55])
        np.testing.assert_array_equal(render_display(frame,[],self.enhancer,False,True),frame[:,::-1])

    def test_roi_rgb_identical_before_after_display_operations(self):
        frame = np.full((120,160,3),(80,110,140),np.uint8)
        original = frame.copy()
        extractor = FacialROIExtractor.__new__(FacialROIExtractor)
        extractor.config = RPPGConfig()
        polygon = np.array([[20,20],[100,20],[100,100],[20,100]],np.int32)
        before = extractor._compute_polygon_rgb(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),polygon)
        for enabled in (True,False,True):
            render_display(frame,[polygon],self.enhancer,enabled,True)
        after = extractor._compute_polygon_rgb(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),polygon)
        np.testing.assert_array_equal(before[0],after[0])
        np.testing.assert_array_equal(frame,original)

    def test_invalid_images_fail_explicitly(self):
        for frame in (np.zeros((3,3)), np.zeros((3,3,3),float), np.zeros((0,3,3),np.uint8)):
            with self.assertRaises(ValueError):
                self.enhancer.enhance(frame)


class TestRawCapture(unittest.TestCase):
    def test_capture_never_mirrors_and_read_is_owned_copy(self):
        frame = np.arange(90,dtype=np.uint8).reshape(5,6,3)
        stream = WebcamStream(mirror=True)
        def read():
            stream._running = False
            return True, frame
        stream._cap = SimpleNamespace(read=read)
        stream._running = True
        stream._capture_loop()
        _,_,captured = stream.read()
        np.testing.assert_array_equal(captured,frame)
        captured[:] = 0
        np.testing.assert_array_equal(stream.read()[2],frame)

    def test_unsupported_driver_properties_are_recorded(self):
        class Camera:
            def isOpened(self): return True
            def set(self,*args): return False
            def get(self,prop): return 640 if prop==cv2.CAP_PROP_FRAME_WIDTH else 480
            def release(self): pass
        with patch('src.capture.webcam.cv2.VideoCapture',return_value=Camera()), patch('src.capture.webcam.threading.Thread'):
            stream = WebcamStream().start()
            self.assertFalse(stream.settings['buffer_size_requested'])
            self.assertFalse(stream.settings['auto_exposure']['set_returned'])
            self.assertFalse(stream.settings['auto_white_balance']['set_returned'])
            stream.stop()

    def test_camera_settles_before_locking_current_values(self):
        class Camera:
            def __init__(self): self.calls=[]; self.reads=0
            def set(self, prop, value): self.calls.append((prop,value,self.reads)); return True
            def get(self, prop):
                if prop==cv2.CAP_PROP_EXPOSURE: return -6
                if prop==cv2.CAP_PROP_WB_TEMPERATURE: return 4500
                return 0
            def read(self): self.reads+=1; return True,np.zeros((4,4,3),np.uint8)
        stream=WebcamStream(); camera=Camera(); stream._cap=camera; stream._backend='DSHOW'
        stream._settle_camera_controls()
        self.assertEqual(camera.reads,45)
        self.assertTrue(stream.settings['auto_exposure']['locked'])
        self.assertTrue(stream.settings['auto_white_balance']['locked'])
        self.assertIn((cv2.CAP_PROP_AUTO_EXPOSURE,1,0),camera.calls)
        self.assertIn((cv2.CAP_PROP_EXPOSURE,-6,45),camera.calls)
        self.assertIn((cv2.CAP_PROP_WB_TEMPERATURE,4500,45),camera.calls)

    def test_unknown_backend_does_not_guess_exposure_values(self):
        calls=[]
        stream=WebcamStream();stream._backend='UNKNOWN'
        stream._cap=SimpleNamespace(set=lambda *args:calls.append(args),get=lambda prop:-1)
        stream._settle_camera_controls()
        self.assertEqual(calls,[])
