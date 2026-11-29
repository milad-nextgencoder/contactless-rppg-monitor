"""Launch the real CLI server in a child process and verify clean timed exit."""
import json
import queue
import re
import subprocess
import sys
import threading
import unittest
import urllib.request
from pathlib import Path


class TestHeadlessIntegration(unittest.TestCase):
    def test_cli_controls_stream_and_clean_shutdown(self):
        root=Path(__file__).resolve().parents[1]
        process=subprocess.Popen([sys.executable,'-u',str(root/'app.py'),'--headless','--port','0',
                                  '--run-seconds','8'],cwd=root.parent,stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        lines=queue.Queue()
        reader=threading.Thread(target=lambda:[lines.put(line) for line in process.stdout],daemon=True)
        reader.start()
        try:
            output=[]
            while True:
                line=lines.get(timeout=30)
                output.append(line)
                match=re.search(r'http://127.0.0.1:(\d+)',line)
                if match:
                    url=match.group(0)
                    break
            for mode in ('POS','CHROM','GREEN'):
                body=json.dumps(dict(action='set_mode',mode=mode)).encode()
                with urllib.request.urlopen(urllib.request.Request(url+'/api/control',data=body),timeout=3) as r:
                    self.assertEqual(json.load(r)['status'],'ok')
            for enabled in (False,True):
                request=urllib.request.Request(url+'/api/control',data=json.dumps(dict(action='set_filter',enabled=enabled)).encode())
                with urllib.request.urlopen(request,timeout=3) as r:
                    self.assertEqual(r.status,200)
                with urllib.request.urlopen(url+'/api/telemetry',timeout=3) as r:
                    data=json.load(r)
                    self.assertEqual(data['studio_filter'],enabled)
                    self.assertEqual(data['mode'],'GREEN')
                    self.assertIsNone(data['bpm'])
            # Leave a streaming client connected while the server exits.
            with urllib.request.urlopen(url+'/video_feed',timeout=3) as stream:
                self.assertEqual(stream.readline(),b'--frame\r\n')
                process.wait(timeout=20)
            self.assertEqual(process.returncode,0)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            reader.join(timeout=3)
            process.stdout.close()
