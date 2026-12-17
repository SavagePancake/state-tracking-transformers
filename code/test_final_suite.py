"""Small CPU regression tests: python -m unittest discover -s code -p test_final_suite.py"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from final_tasks import balanced_path, make_task, NotebookControl
from final_train import ARCHS, matched_width, make_model, train
from final_plan import jobs, baseline_rows, reports
from distributed import Queue
from models import PointerStack

torch.set_num_threads(1)


class FinalSuiteTests(unittest.TestCase):
    def test_manifest(self):
        js=jobs()
        self.assertEqual(len(baseline_rows()),72)
        self.assertEqual(sum(j["group"]=="core" for j in js),72)
        self.assertEqual(sum(j["group"]=="scaling" for j in js),90)
        self.assertEqual(len(set(j["id"] for j in js)),162)
        self.assertEqual(len(jobs(True)),183)
        for group in ("core","scaling"):
            order=[(j["priority"],j["seed"]) for j in js if j["group"]==group]
            self.assertEqual(order,sorted(order))

    def test_paths(self):
        rng=np.random.default_rng(19)
        for peak in (1,2,4,8,16):
            for pairs in (peak,peak+5,peak+17):
                for _ in range(5):
                    path=balanced_path(pairs,peak,rng)
                    depths=np.cumsum(path)
                    self.assertEqual(max(depths),peak)
                    self.assertEqual(depths[-1],0)
                    self.assertGreaterEqual(min(depths),0)

    def test_nested_labels(self):
        for name in ("nested_return","nested_notebook"):
            t=make_task(name,n=5,m=16,depth=4,exact_depth=True)
            x,y,info=t.sample_full(20,32,np.random.default_rng(1))
            for b in range(len(x)):
                stack=[0 if t.notebook else 3]
                for i,token in enumerate(x[b,-32:]):
                    if t.push0<=token<t.pop:stack.append(token-t.push0)
                    elif token==t.pop:stack.pop()
                    elif t.read0<=token<t.noop:
                        key=token-t.read0
                        value=info["vals"][b,stack[-1],key] if t.notebook else stack[-1]
                        self.assertEqual(value,y[b,-32+i])
                    self.assertEqual(info["depth"][b,i],len(stack)-1)
                self.assertEqual(max(info["depth"][b]),4)
                self.assertEqual(len(stack),1)

    def test_notebook(self):
        for n in (3,5,8):
            t=make_task("notebook",n=n,m=4)
            x,y,info=t.sample_full(8,64,np.random.default_rng(1))
            self.assertTrue(np.array_equal(y[:,-64:],np.take_along_axis(info["cand"],info["top"][...,None],axis=-1)[...,0]))
            self.assertTrue((x<t.vocab).all())
            self.assertEqual(t.fields().shape[0],t.vocab)
        for control in ("identity","inverse_pairs"):
            t=NotebookControl(4,8,control)
            _,_,info=t.sample_full(4,32,np.random.default_rng(3))
            if control=="identity":self.assertTrue((info["top"]==0).all())
            else:self.assertTrue((info["top"][:,1::2]==0).all())

    def test_hard_pointer(self):
        torch.manual_seed(8)
        stack=PointerStack(8,4,6)
        x=torch.randn(3,25,8);s=torch.randn(3,25,4)
        # Legacy dense hard forward with gradients enabled vs fast eval.
        for bias in ([0.,0.,0.],[4.,0.,0.],[0.,4.,0.]):
            with torch.no_grad():stack.ctrl.bias.copy_(torch.tensor(bias))
            with torch.enable_grad():r,m=stack(x,s,"hard");a=stack.last_actions.clone()
            with torch.no_grad():r2,m2=stack(x,s,"hard")
            torch.testing.assert_close(r,r2);torch.testing.assert_close(m,m2)
            torch.testing.assert_close(a,stack.last_actions)

    def test_parameter_match_and_causality(self):
        t=make_task("nested_notebook",n=3,m=4)
        x,_,_=t.sample_full(2,8,np.random.default_rng(1))
        x=torch.tensor(np.concatenate([np.full((2,1),t.bos),x],axis=1))
        for arch in ARCHS:
            kw,n,target=matched_width(arch,t)
            self.assertLessEqual(abs(n-target),.01*target)
            model=make_model(arch,t,**kw)
            with torch.no_grad():
                a=model(x)[:,:-3]
                b=model(x[:,:-3])
            torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-4)

    def test_smoke_training_and_resume(self):
        template=next(j for j in jobs() if j["task"]=="nested_notebook" and j["arch"]=="base")
        with tempfile.TemporaryDirectory() as tmp:
            for arch in ARCHS:
                j=dict(template,arch=arch,id="smoke_"+arch,n=3,m=4,steps=1,batch=2,n_eval=2,
                       train_len=8,eval_lens=[8],depth_eval=False)
                out=Path(tmp)/arch
                r=train(j,out)
                self.assertEqual(r["job"],j)
                self.assertTrue((out/"checkpoint.pt").exists())
                self.assertTrue(0<=r["eval"]["8"]["token_acc"]<=1)
                self.assertEqual(train(j,out),r)
                if arch=="stack":
                    # Force eval restart using checkpoint (no retraining).
                    (out/"result.json").unlink()
                    resumed=train(j,out)
                    self.assertEqual(resumed["eval"],r["eval"])

    def test_queue(self):
        j=next(j for j in jobs() if j["group"]=="core")
        with tempfile.TemporaryDirectory() as tmp:
            q=Queue(tmp,[j],lease=60)
            profile={"revision":q.version,"machine":1,"name":"test","heavy_ok":True}
            c=q.claim(profile);self.assertEqual(c["job"],j)
            msg={"id":j["id"],"claim":c["claim"]}
            self.assertTrue(q.heartbeat(msg)["accepted"])
            self.assertEqual(q.claim(profile)["job"],None)
            q.finish({**msg,"release":True})
            c=q.claim(profile);msg["claim"]=c["claim"]
            r={"job":j,"n_params":100,"target_params":100,"train_time_s":1,
               "eval":{"32":{"token_acc":.5,"last_acc":.5,"pos_acc":[.5]*32}}}
            self.assertTrue(q.finish({**msg,"result":r})["accepted"])
            self.assertEqual(q.status()["counts"]["core"]["done"],1)
            self.assertTrue((Path(tmp)/"summary.md").exists())
            self.assertTrue(Queue(tmp,[j]).claim(profile)["finished"])


if __name__=="__main__":unittest.main()
