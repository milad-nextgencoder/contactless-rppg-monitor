import json
import threading
import unittest
import urllib.error
import urllib.request

import app
from src.utils.pdf_report import generate_clinical_pdf


class TestSessionBookmarksAndPdf(unittest.TestCase):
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

    def _post_control(self, payload):
        req = urllib.request.Request(
            self.url + "/api/control",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_bookmark_validation_and_audit_record(self):
        bad_code, _ = self._post_control({"action": "add_bookmark", "label": "   "})
        self.assertEqual(bad_code, 400)

        ok_code, body = self._post_control({"action": "add_bookmark", "label": "Baseline Rest"})
        self.assertEqual(ok_code, 200)
        self.assertEqual(body.get("status"), "ok")
        self.assertEqual(len(app.STATE.audit.events), 1)
        ev = app.STATE.audit.events[0]
        self.assertEqual(ev["action"], "add_bookmark")
        self.assertEqual(ev["label"], "Baseline Rest")
        self.assertIn("utc_timestamp", ev)

        pdf_bytes = generate_clinical_pdf(
            report=app.STATE.audit.report(),
            latest_telemetry=dict(app.STATE.telemetry),
            session_elapsed_seconds=12.0,
            reference_metrics={},
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", pdf_bytes[-128:])
