import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
import app


class TestServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=app.DashboardHTTPServer(("127.0.0.1",0),app.DashboardHTTPHandler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
        cls.url=f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        app.STATE=app.RPPGSharedState()

    def request(self,path,body=None):
        req=urllib.request.Request(self.url+path,data=body,
                                   headers={"Content-Type":"application/json"} if body else {})
        try:
            response=urllib.request.urlopen(req,timeout=5)
        except urllib.error.HTTPError as exc:
            response=exc
        with response:
            return response.status,response.read()

    def test_home_and_schema(self):
        code,html=self.request("/")
        self.assertEqual(code,200)
        self.assertIn(b"Not an FDA-Cleared Medical Device",html)
        code,body=self.request("/api/telemetry")
        data=json.loads(body)
        self.assertEqual(code,200)
        self.assertFalse(data["ready"])
        self.assertIsNone(data["bpm"])
        for key in ("forehead_sqi","left_cheek_sqi","right_cheek_sqi","lf_hf_ratio","pnn50_pct"):
            self.assertIn(key,data)
        self.assertNotIn(b"NaN",body)

    def test_controls_and_invalid_json(self):
        for mode in ("POS","CHROM","GREEN"):
            code,body=self.request("/api/control",json.dumps(dict(action="set_mode",mode=mode)).encode())
            self.assertEqual(code,200)
            self.assertEqual(app.STATE.mode,mode)
            self.assertEqual(json.loads(body)["status"],"ok")
        for body in (b"{",b"[]",b'{"action":"bogus"}',b'{"action":"set_mode","mode":"BAD"}'):
            code,payload=self.request("/api/control",body)
            self.assertEqual(code,400)
            self.assertIn("error",json.loads(payload))

    def test_reference_pair_once_and_export(self):
        app.STATE.publish(dict(app.STATE.telemetry,ready=True,is_reliable=True,bpm=72))
        body=json.dumps(dict(action="add_reference",bpm=70,sequence=1)).encode()
        self.assertEqual(self.request("/api/control",body)[0],200)
        self.assertEqual(self.request("/api/control",body)[0],409)
        _,payload=self.request("/api/telemetry")
        self.assertEqual(json.loads(payload)["reference_metrics"]["mean_bias"],2)
        code,payload=self.request("/api/export/audit")
        report=json.loads(payload)
        self.assertEqual(code,200)
        self.assertEqual(report["processed_windows"],1)
        self.assertEqual(report["events"][0]["reference_bpm"],70)
        code,payload=self.request("/api/export/csv")
        self.assertEqual(code,200)
        self.assertIn(b"utc_timestamp",payload)
        self.assertEqual(self.request("/missing")[0],404)

    def test_filter_toggle_is_audited_without_resetting_acquisition(self):
        app.STATE.publish(dict(app.STATE.telemetry,ready=True,is_reliable=True,bpm=72))
        for enabled in (False,True):
            code,body=self.request('/api/control',json.dumps(dict(action='set_filter',enabled=enabled)).encode())
            self.assertEqual(code,200)
            self.assertEqual(app.STATE.studio_filter,enabled)
            self.assertFalse(app.STATE.reset_requested)
            self.assertTrue(app.STATE.telemetry['ready'])
            self.assertEqual(app.STATE.audit.events[-1]['enabled'],enabled)
            _,body=self.request('/api/telemetry')
            self.assertEqual(json.loads(body)['studio_filter'],enabled)
        code,body=self.request('/api/control',b'{"action":"set_filter","enabled":"false"}')
        self.assertEqual(code,400)

    def test_mjpeg_status_boundary_and_decodable_frame(self):
        import cv2
        import numpy as np
        with urllib.request.urlopen(self.url+'/video_feed',timeout=5) as response:
            self.assertEqual(response.status,200)
            self.assertIn('boundary=frame',response.headers['Content-Type'])
            self.assertEqual(response.readline(),b'--frame\r\n')
            self.assertEqual(response.readline(),b'Content-Type: image/jpeg\r\n')
            length=int(response.readline().decode().split(':')[1].strip())
            self.assertEqual(response.readline(),b'\r\n')
            image=cv2.imdecode(np.frombuffer(response.read(length),np.uint8),cv2.IMREAD_COLOR)
            self.assertEqual(image.shape,(360,640,3))
