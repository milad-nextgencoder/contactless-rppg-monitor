import json
import threading
import unittest
import urllib.request

import numpy as np

import app
from src.dsp.pipeline import empty_telemetry
from src.utils.pdf_report import generate_clinical_pdf


def _pdf_page_count(pdf_bytes: bytes) -> int:
    # Count PDF page objects (/Type /Page, excluding /Type /Pages)
    text = pdf_bytes.decode("latin1", errors="ignore")
    pages = [
        line for line in text.splitlines()
        if "/Type /Page" in line and "/Type /Pages" not in line
    ]
    return len(pages)


class TestSinglePageClinicalPdf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = app.DashboardHTTPServer(("127.0.0.1", 0), app.DashboardHTTPHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        app.STATE = app.RPPGSharedState()

    def test_empty_session_single_page_pdf(self):
        report = app.STATE.audit.report()
        pdf_bytes = generate_clinical_pdf(
            report=report,
            latest_telemetry=dict(app.STATE.telemetry),
            session_elapsed_seconds=3.0,
            reference_metrics={},
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf_bytes[-128:])
        self.assertEqual(_pdf_page_count(pdf_bytes), 1)

    def test_populated_session_single_page_pdf_via_api(self):
        app.STATE.mode = "DUAL"
        t = np.linspace(0.0, 12.0, 360)
        wave = np.sin(2.0 * np.pi * 1.2 * t).tolist()
        neural_wave = np.sin(2.0 * np.pi * 1.2 * t + 0.15).tolist()
        fft_bpm = np.linspace(42.0, 180.0, 100).tolist()
        fft_power = np.exp(-0.5 * ((np.linspace(42.0, 180.0, 100) - 72.0) / 3.0) ** 2).tolist()

        for i in range(5):
            tel = empty_telemetry(mode="DUAL")
            tel.update(
                ready=(i != 2),
                is_reliable=(i != 2),
                abstained=(i == 2),
                bpm=None if i == 2 else 71.0 + i * 0.5,
                bpm_uncertainty=None if i == 2 else 1.2,
                classical_bpm=70.8 + i * 0.4,
                classical_snr_db=8.2,
                classical_sqi=80.0,
                neural_bpm=71.4 + i * 0.5,
                neural_snr_db=9.0,
                neural_sqi=85.0,
                neural_inference_ms=4.5,
                disagreement_bpm=0.6,
                fusion_decision="ABSTAINED" if i == 2 else "FUSED_AGREEMENT",
                respiration_brpm=14.0,
                rmssd_ms=40.0,
                sdnn_ms=49.0,
                pnn50_pct=19.5,
                lf_power_ms2=410.0,
                hf_power_ms2=305.0,
                lf_hf_ratio=1.34,
                stress_score=26.0,
                sqi_score=20.0 if i == 2 else 84.0,
                snr_db=-2.0 if i == 2 else 8.6,
                forehead_sqi=86.0,
                left_cheek_sqi=82.0,
                right_cheek_sqi=78.0,
                waveform=wave,
                neural_waveform=neural_wave,
                peaks=[20, 45, 70, 95, 120],
                fft_bpm=fft_bpm,
                fft_power=fft_power,
                guidance="Steady dual-engine optical lock",
            )
            app.STATE.publish(tel)

        req = urllib.request.Request(
            self.url + "/api/control",
            data=json.dumps({"action": "add_reference", "bpm": 72.0, "sequence": 5}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)

        with urllib.request.urlopen(self.url + "/api/export/pdf", timeout=15) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers["Content-Type"], "application/pdf")
            self.assertIn(".pdf", resp.headers["Content-Disposition"])
            pdf_bytes = resp.read()

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf_bytes[-128:])
        self.assertEqual(_pdf_page_count(pdf_bytes), 1)
