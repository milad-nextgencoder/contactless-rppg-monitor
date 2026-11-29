import unittest
import numpy as np
from src.capture.roi_extractor import FacialROIExtractor
from src.config import RPPGConfig
from src.dsp.fusion import fuse_roi_signals
from src.dsp.pipeline import WindowAnalyzer
from src.quality.sqi import SignalQualityAssessor
from benchmarks.run_benchmark import synthetic_case


class TestROIQuality(unittest.TestCase):
    def test_glare_shadow_pixels(self):
        extractor = FacialROIExtractor.__new__(FacialROIExtractor)
        extractor.config = RPPGConfig()
        polygon = np.array([[0,0],[19,0],[19,19],[0,19]],np.int32)
        for value in (0,10,250,255):
            rgb,count = extractor._compute_polygon_rgb(np.full((20,20,3),value,np.uint8),polygon)
            self.assertIsNone(rgb)
        rgb,count = extractor._compute_polygon_rgb(np.full((20,20,3),100,np.uint8),polygon)
        np.testing.assert_equal(rgb,[100,100,100])
        self.assertEqual(count,400)

    def test_occluded_forehead_excluded(self):
        traces,motion = synthetic_case(78,1,"occlusion",42)
        raw,clean,quality,weights = fuse_roi_signals(traces,RPPGConfig(),motions=motion)
        self.assertGreater(len(clean),0)
        self.assertEqual(weights["forehead"],0)
        self.assertAlmostEqual(sum(weights.values()),1)
        self.assertGreater(weights["left_cheek"],0)
        self.assertGreater(weights["right_cheek"],0)
        self.assertLess(quality["forehead"],quality["left_cheek"])

    def test_motion_and_low_light_hard_gates(self):
        t = np.arange(900)/30
        wave = np.sin(2*np.pi*1.2*t)
        assessor = SignalQualityAssessor()
        for motion,rgb in (([0.03],np.array([140,110,95])),([0],np.array([10,10,10]))):
            self.assertFalse(assessor.evaluate(wave,72,motion,rgb).is_reliable)
        self.assertFalse(assessor.evaluate(wave,72,[],None,False).is_reliable)

    def test_no_accepted_signal_never_publishes_vitals(self):
        for condition in ("motion","low_light"):
            traces,motions = synthetic_case(78,1,condition,42)
            data = WindowAnalyzer(RPPGConfig()).analyze(traces,motions=motions)
            self.assertFalse(data["ready"])
            self.assertIsNone(data["bpm"])
