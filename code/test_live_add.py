"""Regression tests for the live coordinator submission path."""
import concurrent.futures
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from distributed import Queue, request, revision
from final_plan import jobs

SPEC = dict(task="nested_notebook", arch="stack", n=4, m=8, seed=0, priority=1)
CLI = [sys.executable, str(Path(__file__).with_name("distributed.py"))]


class LiveAddTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_transaction(self):
        q = Queue(self.root, jobs())
        profile = dict(revision=q.version, name="test", workers=1)
        lease = q.claim(profile)
        before = q.statefile.read_bytes()
        with self.assertRaises(ValueError):
            q.add([SPEC, dict(SPEC, seed=-1)])
        with patch("distributed.atomic_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                q.add([SPEC])
        self.assertEqual(before, q.statefile.read_bytes())
        self.assertEqual(len(q.manifest), 162)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(q.add, [[SPEC]]*4))
        self.assertEqual(sum(r["added"] for r in replies), 1)
        with self.assertRaises(ValueError):
            q.add([dict(SPEC,priority=9)])
        q = Queue(self.root, jobs())
        self.assertEqual(len(q.manifest), 163)
        msg = dict(id=lease["job"]["id"],claim=lease["claim"])
        self.assertTrue(q.heartbeat(msg)["accepted"])
        for _ in range(17):
            self.assertEqual(q.claim(profile)["job"]["setting"],"nested_notebook_n3_m16")
        self.assertEqual(q.claim(profile)["job"]["setting"],"nested_notebook_n4_m8")

    def test_server(self):
        self.token = secrets.token_urlsafe()
        args = ["--dir",str(self.root)]
        # Start from a drained queue with archived results.
        results = self.root/"results"
        results.mkdir()
        for j in jobs():
            record = dict(job=j, n_params=100, train_time_s=1,
                          eval={"32":dict(token_acc=.5,last_acc=.5,pos_acc=[.5]*32)})
            (results/(j["id"]+".json")).write_text(json.dumps(record))
        proc = subprocess.Popen(CLI+["serve",*args,"--port","0","--keep-workers"],
                                env=dict(os.environ, STT_TOKEN=self.token),stdout=subprocess.DEVNULL)
        try:
            endpoint = self.root/"submit.json"
            for _ in range(100):
                if endpoint.exists() or proc.poll() is not None:
                    break
                time.sleep(.05)
            self.url = json.loads(endpoint.read_text())["url"]
            if os.name=="posix":
                self.assertEqual(endpoint.stat().st_mode & 0o077, 0)
            with self.assertRaisesRegex(ValueError, "401"):
                request(self, "/add", [SPEC])
            profile = dict(name="test",revision=revision(),workers=1)
            self.assertEqual(request(self,"/claim",profile),dict(job=None,finished=False))
            f = self.root/"runs.json"
            f.write_text(json.dumps([SPEC]))
            for n in [1,0]:
                out = subprocess.check_output(CLI+["add",*args,"--file",str(f)],text=True)
                self.assertIn(f"Added {n},",out)
            self.assertEqual(request(self,"/status")["counts"]["extra"]["pending"],1)
            lease = request(self,"/claim",profile)
            self.assertEqual(lease["job"]["setting"],"nested_notebook_n4_m8")
            msg = dict(id=lease["job"]["id"],claim=lease["claim"])
            self.assertTrue(request(self,"/heartbeat",msg)["accepted"])
            out=subprocess.check_output(CLI+["add",*args,"--suite","both","--pilot"],text=True)
            self.assertIn("Added 18,",out)
            self.assertIsNone(request(self,"/claim",profile)["job"])
            job=request(self,"/claim",dict(profile,study_v2=True))["job"]
            self.assertEqual(job["task"],"shakespeare")
        finally:
            proc.terminate()
            proc.wait(timeout=5)
