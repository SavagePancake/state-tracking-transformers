import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from stt_dashboard import monitor, render, snapshot


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(machines={}, manifest=[], jobs={})
        for i, name, group in [(1, "Mac", "core"), (4, "Air", "scaling")]:
            self.state["machines"][name] = dict(machine=i, name=name, group=group,
                                                seen=995, workers=1, steps_per_second=None)

    def job(self, owner="Mac", status="done", seconds=60, **kw):
        group = self.state["machines"][owner]["group"]
        uid = str(len(self.state["jobs"]))
        self.state["manifest"].append(dict(group=group, id=uid, arch="stack"))
        row = dict(status=status, owner=owner, started=1000-seconds, claim="secret", **kw)
        if status == "done":
            row["finished"] = 1000
        self.state["jobs"][uid] = row
        return row

    def test_parallel_groups_and_ranking(self):
        self.job("Mac")
        self.job("Mac", "pending")
        self.job("Air", seconds=120)
        self.job("Air", seconds=120)
        self.job("Air", "pending")
        s = snapshot(self.state, 1000)
        self.assertEqual(s["eta_seconds"], {"core": 60, "scaling": 120})
        self.assertEqual(s["completed_by"], {"Mac": 1, "Air": 2})
        self.assertNotIn("secret", json.dumps(s))
        plain = render(s, color=False)
        self.assertIn("60.0% done   40.0% left", plain)
        self.assertIn("ETA  ~2m", plain)
        self.assertLess(plain.index("Air"), plain.index("Mac "))
        self.assertNotIn("\033", plain)
        self.assertIn("\033[92m", render(s))
        self.assertIn("\033[91m", render(s))

    def test_running_and_blockers(self):
        row = self.job(status="leased", progress={"step": 75, "steps": 100})
        self.assertEqual(snapshot(self.state, 1000)["eta_seconds"]["core"], 20)
        self.assertIn("no recent workers", render(snapshot(self.state, 1200)))
        row["status"] = "failed"
        self.assertIn("retry failed jobs", render(snapshot(self.state, 1000)))
        row.update(status="done", finished=1000, attempts=3)
        s = snapshot(self.state, 1000)
        self.assertEqual(s["completed_by"], {"Mac": 1})
        self.assertIn("ETA  finished", render(s))

    def test_parallel_slots_and_hardware(self):
        self.state["machines"]["Mac"].update(workers=2, steps_per_second=20)
        self.job()
        self.job(status="pending")
        self.job(status="pending")
        self.assertEqual(snapshot(self.state, 1000)["eta_seconds"]["core"], 60)
        self.state["machines"]["Mac"]["seen"] = 700
        self.state["machines"]["Air"].update(group="core", steps_per_second=5)
        self.assertEqual(snapshot(self.state, 1000)["eta_seconds"]["core"], 240)

    def test_local_and_legacy_remote(self):
        self.job(status="pending")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "queue.json"
            data = json.dumps(self.state)
            path.write_text(data)
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                monitor(path.parent, raw=True)
            self.assertEqual(path.read_text(), data)
            old = json.loads(buf.getvalue())
            del old["completed_by"], old["eta_seconds"]
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                monitor(None, remote=lambda _: old)
            self.assertIn("Older server", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
