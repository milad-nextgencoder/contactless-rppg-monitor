import unittest
import numpy as np
from benchmarks.clinical_metrics import clinical_metrics


class TestClinicalMetrics(unittest.TestCase):
    def test_analytical_vector(self):
        m = clinical_metrics([61,72,83,94],[60,70,80,90])
        self.assertAlmostEqual(m["mae"],2.5)
        self.assertAlmostEqual(m["rmse"],np.sqrt(7.5))
        self.assertAlmostEqual(m["mean_bias"],2.5)
        self.assertAlmostEqual(m["sd_difference"],np.sqrt(5/3))
        self.assertAlmostEqual(m["loa_lower"],2.5-1.96*np.sqrt(5/3))
        self.assertAlmostEqual(m["loa_upper"],2.5+1.96*np.sqrt(5/3))
        self.assertAlmostEqual(m["pearson_r"],1)
        self.assertLess(m["pearson_p"],1e-10)

    def test_rejection_and_missing_denominator(self):
        m = clinical_metrics([60,90,np.nan,70],[61,60,65,70],[True,False,True,True])
        self.assertEqual(m["sqi_coverage_pct"],75)
        self.assertEqual(m["paired_windows"],2)
        self.assertEqual(m["mae"],0.5)
        self.assertIsNone(m["pearson_r"])

    def test_degenerate(self):
        self.assertIsNone(clinical_metrics([],[])["mae"])
        self.assertIsNone(clinical_metrics([1],[2])["loa_lower"])
        self.assertIsNone(clinical_metrics([1]*4,[2]*4)["pearson_r"])
        with self.assertRaises(ValueError):
            clinical_metrics([1],[1,2])
