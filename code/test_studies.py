from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import final_train
from distributed import Queue
from final_plan import jobs, study_specs, study_job, reports, atomic_json
from language import Shakespeare, score_text

torch.set_num_threads(1)


class StudyTests(unittest.TestCase):
    def test_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = Queue(tmp, jobs())
            self.assertEqual(q.add(study_specs("both", True))["added"],18)
            self.assertEqual(q.add(study_specs("both"))["added"],36)
            q = Queue(tmp,jobs())
            self.assertEqual(q.add(study_specs("both"))["skipped"],54)
            for j in jobs():
                q.state["jobs"][j["id"]]["status"]="done"
            profile=dict(name="old",revision=q.version)
            self.assertIsNone(q.claim(profile)["job"])
            self.assertEqual(q.claim(dict(profile,study_v2=True))["job"]["task"],"shakespeare")

    def test_ppl(self):
        class Uniform(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight=torch.nn.Parameter(torch.zeros(4))
            def forward(self,x):
                return self.weight.expand(*x.shape,4)
        score=score_text(Uniform(),np.arange(24)%4,5,2)
        self.assertEqual(score["scored_tokens"],23)
        self.assertAlmostEqual(score["perplexity"],4,places=5)
        self.assertAlmostEqual(score["bits_per_char"],2,places=5)

    @patch("language.corpus", return_value="abcd"*800)
    def test_shift_resume_and_reports(self,_):
        task=Shakespeare()
        x,y,_=task.batch(3,64,np.random.default_rng(7))
        self.assertTrue(torch.equal(x[:,1:],y[:,:-1]))
        j=dict(study_job(study_specs("language")[0]),steps=1,batch=2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            r=final_train.train(j,root)
            (root/"result.json").unlink()
            self.assertEqual(final_train.train(j,root)["eval"],r["eval"])
            atomic_json(root/"results"/(j["id"]+".json"),r)
            reports(root,[j])
            self.assertIn("Test PPL",(root/"summary.md").read_text())
            self.assertIn("test_ppl",(root/"language.csv").read_text())
            self.assertNotIn("shakespeare",(root/"runs.csv").read_text())

    def test_auto_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            job=Path(tmp)/"job.json"
            atomic_json(job,study_job(study_specs("sizes")[0]))
            with patch.object(sys,"argv",["train","--job",str(job),"--out",tmp]), \
                 patch("torch.cuda.is_available",return_value=True), \
                 patch("final_train.train",side_effect=[RuntimeError("simulated error"),{}]) as run:
                final_train.main()
                self.assertEqual([c.args[-1] for c in run.call_args_list],["cuda","cpu"])
        with patch("torch.cuda.is_available",return_value=False),patch("torch.backends.mps.is_available",return_value=True):
            self.assertEqual(final_train.resolve_device("auto"),"mps")
