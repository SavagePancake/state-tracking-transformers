import json
import tempfile
import unittest
from pathlib import Path
from distributed import Queue
from final_plan import jobs, priority
from stt_dashboard import render, throughput


class PriorityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = jobs()
        self.q = Queue(self.root, self.plan)
        self.old = dict(name="machine4-Old.local", machine=4, workers=1, revision=self.q.version)
        self.new = dict(name="New", client_id="abc", workers=2, revision=self.q.version)

    def test_shared(self):
        for i,j in enumerate(sorted(self.plan,key=priority)):
            result = self.q.claim(self.old if i%2==0 else self.new)
            self.assertEqual(result["job"], j)
        self.assertFalse(self.q.claim(self.old)["finished"])
        self.assertEqual(len(self.q.status()["running"]), 162)

    def test_reconnect(self):
        lease = self.q.claim(self.old)
        j = lease["job"]
        msg = dict(id=j["id"], claim=lease["claim"])
        path = self.root/"queue.json"
        state = json.loads(path.read_text())
        del state["order"], state["shared"]
        state["machines"][self.old["name"]] = dict(self.old,group="scaling")
        path.write_text(json.dumps(state))
        q = Queue(self.root,self.plan)
        self.assertTrue(q.heartbeat(msg)["accepted"])
        result = dict(job=j, n_params=100, target_params=100, train_time_s=55,
                      eval={"32":dict(token_acc=.5,last_acc=.4,pos_acc=[.5]*32)})
        self.assertTrue(q.finish(dict(msg,result=result))["accepted"])
        self.assertIn("Old",render(q.status()))
        q.claim(dict(self.new,host="Old.local",name="Friend"))
        s=q.status()
        self.assertEqual(len(s["machines"]),1)
        self.assertIn("Friend",render(s))
        self.assertEqual(s["completed_by"],{self.old["name"]:1})
        self.assertNotIn(lease["claim"],json.dumps(s))
        self.assertEqual(Queue(self.root,self.plan).status()["counts"]["core"]["done"],1)

    def test_add(self):
        specs=[dict(task="nested_notebook",n=4,m=8,arch="stack",seed=0,priority=2)]
        q=Queue(self.root,self.plan,extras=specs)
        self.assertEqual(len(q.manifest),163)
        self.assertEqual(q.order[36]["setting"],"nested_notebook_n4_m8")
        self.assertEqual(Queue(self.root,self.plan).manifest,q.manifest)
        self.assertEqual(Queue(self.root,self.plan,extras=specs).manifest,q.manifest)
        for bad in [dict(specs[0],priority=1),dict(specs[0],id="../test"),
                    dict(task="parity",arch="lstm",seed=0)]:
            with self.assertRaises(ValueError):
                Queue(self.root,self.plan,extras=[bad])
        self.assertEqual(Queue(self.root,self.plan).manifest,q.manifest)

    def test_rate(self):
        job=dict(steps=3000)
        r=dict(owner="Mac",started=10,finished=110,status="done")
        rows=[(job,r),(job,dict(r,started=60,finished=160)),
              (job,dict(r,started=200,status="leased",progress=dict(step=1000))),
              (job,dict(r,attempts=2))]
        self.assertEqual(throughput(rows,250),{"Mac":35})

if __name__ == "__main__":
    unittest.main()
