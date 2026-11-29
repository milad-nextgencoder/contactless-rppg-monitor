import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmarks.run_benchmark import recorded_benchmark, reference_at, synthetic_case
from src.config import RPPGConfig


class TestRecordedBenchmarks(unittest.TestCase):
    def test_alignment_never_extrapolates(self):
        rows=[dict(timestamp="1",bpm="70"),dict(timestamp="2",bpm="72")]
        self.assertEqual(reference_at(rows,1.1,0.2),70)
        self.assertIsNone(reference_at(rows,4,0.2))

    def test_rgb_csv_replays_all_algorithms(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"rgb.csv"
            ref=Path(directory)/"ref.csv"
            traces,_=synthetic_case(78,1,"steady",42,duration=RPPGConfig().window_seconds)
            with path.open("w",newline="") as f:
                writer=csv.writer(f);writer.writerow(["timestamp","r","g","b"])
                for i,rgb in enumerate(traces["forehead"]):
                    writer.writerow([i/30,*rgb])
            ref.write_text("timestamp,bpm\n16,78\n")
            rows=recorded_benchmark(path,ref,RPPGConfig(),1)
            self.assertEqual(len(rows),3)
            for row in rows:
                self.assertTrue(row["accepted"])
                self.assertAlmostEqual(row["estimate_bpm"],78,delta=1)

    def test_telemetry_preserves_rejected_windows_and_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"session.csv"; ref=Path(directory)/"ref.csv"
            path.write_text("elapsed_seconds,mode,bpm,ready,is_reliable\n1,CHROM,72,True,True\n2,CHROM,,False,False\n")
            ref.write_text("timestamp,bpm\n1,70\n2,71\n")
            rows=recorded_benchmark(path,ref,RPPGConfig(),0.1)
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]["mode"],"CHROM")
            self.assertFalse(rows[1]["accepted"])
