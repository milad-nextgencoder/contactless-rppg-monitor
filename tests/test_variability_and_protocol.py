import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.config import RPPGConfig
from src.dsp.resampler import resample_rgb_series
from src.dsp.variability import interval_metrics, pulse_intervals, respiration_fusion
from src.dsp.vitals_extractor import VitalsExtractor
from src.utils.audit_logger import AuditLogger


class TestVariability(unittest.TestCase):
    def test_known_intervals_and_adjacency(self):
        m = interval_metrics([1000,1060,1000,1040])
        self.assertAlmostEqual(m["rmssd_ms"],np.sqrt((3600+3600+1600)/3))
        self.assertAlmostEqual(m["sdnn_ms"],30)
        self.assertAlmostEqual(m["pnn50_pct"],200/3)
        g = interval_metrics([1000,2000,1040,1050],valid=[True,False,True,True])
        self.assertEqual(g["rmssd_ms"],10)
        self.assertEqual(g["pnn50_pct"],0)

    def test_frequency_power_known_tachogram(self):
        t = np.arange(0,320,0.8)
        ibi = 800+40*np.sin(2*np.pi*0.1*t)+20*np.sin(2*np.pi*0.25*t)
        m = interval_metrics(ibi,t)
        self.assertAlmostEqual(m["lf_power_ms2"],800,delta=90)
        self.assertAlmostEqual(m["hf_power_ms2"],200,delta=50)
        self.assertAlmostEqual(m["lf_hf_ratio"],4,delta=1)
        self.assertIsNone(interval_metrics(ibi[:100],t[:100])["lf_hf_ratio"])
        mask = np.ones(len(ibi),bool); mask[50]=False
        self.assertIsNone(interval_metrics(ibi,t,mask)["lf_hf_ratio"])

    def test_peak_refinement_constant_rate(self):
        t = np.arange(1800)/30
        wave = np.sin(2*np.pi*1.23*t)
        _,times,ibi,valid = pulse_intervals(wave,30,73.8)
        m = interval_metrics(ibi,times[1:],valid)
        self.assertLess(m["rmssd_ms"],0.2)
        self.assertLess(m["sdnn_ms"],0.2)
        self.assertEqual(m["pnn50_pct"],0)

    def test_respiration_baseline_amplitude_and_rsa(self):
        t = np.arange(1800)/30
        resp = np.sin(2*np.pi*0.25*t)
        phase = 2*np.pi*1.2*t-0.16*np.cos(2*np.pi*0.25*t)
        clean = (1+0.2*resp)*np.sin(phase)
        result = respiration_fusion(clean+0.4*resp,clean,30,bpm=72)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result,15,delta=1)
        self.assertIsNone(respiration_fusion(clean[:300],clean[:300],30))
        self.assertIsNone(respiration_fusion(np.zeros(1800),np.zeros(1800),30))

    def test_hrv_short_window_unavailable(self):
        t=np.arange(360)/30
        wave=np.sin(2*np.pi*1.2*t)
        v=VitalsExtractor().analyze(wave,wave)
        self.assertFalse(v.hrv_available)
        self.assertIsNone(v.pnn50_pct)
        self.assertIsNone(v.lf_hf_ratio)


class TestProtocolAndResampling(unittest.TestCase):
    def test_protocol_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"protocol.json"
            config=RPPGConfig()
            config.export_json(path)
            self.assertEqual(config,RPPGConfig.load_json(path))
        for kwargs in ({"target_fs":0},{"hr_band_hz":(3,20)},{"min_reliable_sqi":101},
                       {"frequency_hrv_min_seconds":12},{"roi_weights":{"forehead":1}}):
            with self.assertRaises(ValueError):
                RPPGConfig(**kwargs)

    def test_pchip_bounds_duplicate_sort_and_short_fallback(self):
        t,rgb=resample_rgb_series([0,0.1,0.2,0.3],np.repeat([[0],[1],[1],[2]],3,axis=1),30)
        self.assertTrue(np.all(np.diff(rgb[:,0]) >= 0))
        self.assertLessEqual(rgb.max(),2)
        t,rgb=resample_rgb_series([1,0,0],[[3,3,3],[0,0,0],[9,9,9]],2)
        np.testing.assert_allclose(rgb[:,0],[0,1.5,3])
        with self.assertRaises(ValueError):
            resample_rgb_series([0,1],[[0,0,0],[np.nan,0,0]])

    def test_audit_rejections_and_csv(self):
        audit=AuditLogger(RPPGConfig())
        audit.record(dict(bpm=None,is_reliable=False,ready=False))
        audit.record(dict(bpm=72,is_reliable=True,ready=True))
        self.assertEqual(audit.report()["sqi_rejection_count"],1)
        self.assertEqual(audit.report()["processed_windows"],2)
        self.assertIn("protocol_sha256",audit.metadata)
        self.assertIn("utc_timestamp",audit.csv())
