"""Quick checks (a few seconds on a CPU):  python code/tests.py"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import experiments as ex
from models import PointerStack, DeltaProductMixer, affine_scan, affine_scan_sequential, set_scan
from tasks import balanced_path, make_task
from train import ARCHS, matched_width, make_model, train

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


class Tasks(unittest.TestCase):
    def test_balanced_paths(self):
        rng = np.random.default_rng(19)
        for peak in (1, 2, 4, 8, 16):
            for pairs in (peak, peak+5, peak+17):
                depths = np.cumsum(balanced_path(pairs, peak, rng))
                self.assertEqual(max(depths), peak)
                self.assertEqual(depths[-1], 0)
                self.assertGreaterEqual(min(depths), 0)

    def test_nested_labels(self):
        """Replay every sequence with a real stack and check each label."""
        for name in ("nested_return", "nested_notebook"):
            t = make_task(name, n=5, m=16, depth=4, exact_depth=True)
            x, y, info = t.sample_full(20, 32, np.random.default_rng(1))
            for b in range(len(x)):
                stack = [0 if t.notebook else 3]
                for i, token in enumerate(x[b, -32:]):
                    if t.push0 <= token < t.pop: stack.append(token-t.push0)
                    elif token == t.pop: stack.pop()
                    elif t.read0 <= token < t.noop:
                        key = token-t.read0
                        value = info["vals"][b, stack[-1], key] if t.notebook else stack[-1]
                        self.assertEqual(value, y[b, -32+i])
                    self.assertEqual(info["depth"][b, i], len(stack)-1)
                self.assertEqual(max(info["depth"][b]), 4)
                self.assertEqual(len(stack), 1)

    def test_notebook_labels(self):
        for n in (3, 5, 8):
            t = make_task("notebook", n=n, m=4)
            x, y, info = t.sample_full(8, 64, np.random.default_rng(1))
            self.assertTrue(np.array_equal(y[:, -64:], np.take_along_axis(info["cand"], info["top"][..., None], axis=-1)[..., 0]))
            self.assertTrue((x < t.vocab).all())
            self.assertEqual(t.fields().shape[0], t.vocab)


class Models(unittest.TestCase):
    def test_scans_agree(self):
        """Parallel prefix scan = step-by-step recurrence = factored form."""
        torch.manual_seed(0)
        t = make_task("parity")
        m = make_model("state", t)
        x = torch.randn(3, 37, 64)
        states = []
        for mode in ("parallel", "sequential", "factored"):
            set_scan(mode)
            states.append(m.blocks[0].state(x))
        set_scan("factored")
        torch.testing.assert_close(states[0], states[1], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(states[0], states[2], atol=1e-5, rtol=1e-4)
        A, b = torch.randn(2, 9, 4, 4) * .3, torch.randn(2, 9, 4)
        torch.testing.assert_close(affine_scan(A, b), affine_scan_sequential(A, b), atol=1e-5, rtol=1e-4)

    def test_hard_stack_fast_path(self):
        """The fast integer-pointer hard stack equals the dense hard stack."""
        torch.manual_seed(8)
        stack = PointerStack(8, 4, 6)
        x = torch.randn(3, 25, 8); s = torch.randn(3, 25, 4)
        for bias in ([0., 0., 0.], [4., 0., 0.], [0., 4., 0.]):
            with torch.no_grad(): stack.ctrl.bias.copy_(torch.tensor(bias))
            with torch.enable_grad(): r, m = stack(x, s, "hard"); a = stack.last_actions.clone()
            with torch.no_grad(): r2, m2 = stack(x, s, "hard")
            torch.testing.assert_close(r, r2); torch.testing.assert_close(m, m2)
            torch.testing.assert_close(a, stack.last_actions)

    def test_deltaproduct_chunked(self):
        torch.manual_seed(1)
        mix = DeltaProductMixer(32, 4)
        x = torch.randn(2, 21, 32)
        torch.testing.assert_close(mix(x), mix.forward_recurrent(x), atol=1e-4, rtol=1e-3)

    def test_matched_and_causal(self):
        """Every model is within 1% of the parameter target and never looks ahead."""
        t = make_task("nested_notebook", n=3, m=4)
        x, _, _ = t.sample_full(2, 8, np.random.default_rng(1))
        x = torch.tensor(np.concatenate([np.full((2, 1), t.bos), x], axis=1))
        for arch in ARCHS:
            kw, n, target = matched_width(arch, t)
            self.assertLessEqual(abs(n-target), .01*target)
            model = make_model(arch, t, **kw)
            with torch.no_grad():
                torch.testing.assert_close(model(x)[:, :-3], model(x[:, :-3]), atol=1e-5, rtol=1e-4)


class Training(unittest.TestCase):
    def test_tiny_runs_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arch in ARCHS:
                j = dict(ex.make_job("nested_notebook_n3_m4", arch, 0), id="tiny_"+arch, steps=2, batch=4,
                         n_eval=4, train_len=8, eval_lens=[8], eval_depths=[1, 2], depth_eval_len=12, depth_n_eval=2)
                out = Path(tmp)/arch
                r = train(j, out)
                self.assertTrue((out/"checkpoint.pt").exists())
                self.assertTrue(0 <= r["eval"]["8"]["token_acc"] <= 1)
                self.assertEqual(train(j, out), r)            # finished: returns the saved result
                if arch == "stack":
                    self.assertIn("8", r["eval_hard"])
                    (out/"result.json").unlink()              # resume from the checkpoint
                    self.assertEqual(train(j, out)["eval"], r["eval"])


class PaperResults(unittest.TestCase):
    def test_runs_csv_covers_the_paper(self):
        rows = ex.read_runs(ROOT/"results")
        self.assertEqual({r["setting"] for r in rows}, set(ex.SETTINGS))
        known = {(j["setting"], j["arch"], j["seed"]) for j in ex.select(["all"])}
        for r in rows:
            self.assertIn((r["setting"], r["arch"], int(r["seed"])), known)

    def test_table1(self):
        paper = {"parity": [86.5, 85.0, 51.1, 100.0, 99.3], "s3": [96.1, 96.9, 16.7, 100.0, 96.9],
                 "dyck": [97.1, 99.6, 89.1, 96.7, 95.2], "notebook_m16": [76.0, 75.1, 45.2, 19.1, 44.6],
                 "notebook_n5_m16": [63.8, 61.8, 38.4, 14.6, 35.3],
                 "nested_notebook_n3_m16": [74.9, 98.6, 63.1, 16.3, 59.1],
                 "nested_notebook_n5_m16": [71.0, 99.9, 53.4, 13.8, 48.1]}
        table = ex.mean_table(ex.read_runs(ROOT/"results"))
        for s, values in paper.items():
            for arch, v in zip(ex.TABLE_ARCHS, values):
                self.assertEqual(round(100*table[s, arch][0], 1), v, (s, arch))


if __name__ == "__main__":
    unittest.main(verbosity=2)
