"""Shared priority scheduler for the final-suite experiments.

Run a coordinator on a trusted LAN/Tailscale connection; the workers claim
priority-ordered jobs, heartbeat, and upload results as they finish. Faster
machines naturally claim more jobs. No shared filesystem or Git writes needed.
"""
import argparse
import concurrent.futures
import hmac
import tempfile
import hashlib
import json
import os
import platform
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from final_plan import ROOT, jobs, reports, atomic_json, extend, priority, study_specs
from stt_dashboard import monitor, snapshot


def revision():
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()


def compatible_revisions(current):
    """Recognize a previous protocol for legacy jobs only."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    parent = git("rev-parse", "--verify", current+"^")
    allowed = {current}
    if parent.returncode == 0:
        prev = parent.stdout.strip()
        diff = git("diff", "--name-only", prev, current)
        old = git("rev-parse", prev+":code/distributed.py")
        safe = {"code/distributed.py", "code/test_live_add.py", "code/FINAL_EXPERIMENTS.md"}
        if (diff.returncode == 0 and set(diff.stdout.splitlines()) <= safe
                and old.stdout.strip() == "56950c56006e4e0157f1bc3ae6fb62cd3436ad36"):
            allowed.add(prev)
        # Workers on the immediately preceding live-add release can finish v1.
        if old.stdout.strip()=="02eab2e18ff5fb2d93e2218035f67a8a197b01b0":
            allowed.add(prev)
    return allowed


class Queue:
    def __init__(self, path, manifest, lease=900, attempts=3, retry=False, extras=None):
        self.root=Path(path);self.root.mkdir(parents=True,exist_ok=True)
        (self.root/"results").mkdir(exist_ok=True)
        self.lock=threading.RLock(); self.lease=lease;self.attempts=attempts
        self.version=revision()
        self.compatible=compatible_revisions(self.version)
        self.statefile=self.root/"queue.json"
        if self.statefile.exists():
            self.state=json.loads(self.statefile.read_text())
            saved=self.state["manifest"]
            if [j for j in saved if j["group"]!="extra"]!=manifest:
                raise ValueError("manifest changed; use same --diagnostics setting or a new --dir")
            manifest=saved
        else:
            self.state={"jobs":{},"machines":{}}
        if extras is not None:
            manifest=extend(manifest,extras)
        self.manifest=manifest
        self.by_id={j["id"]:j for j in manifest}
        if len(self.by_id)!=len(manifest):raise ValueError("duplicate job ID")
        self.state.update(manifest=manifest, shared=True)
        self.order=sorted(manifest,key=priority)
        self.state["order"]=[j["id"] for j in self.order]
        for j in manifest:
            r=self.state["jobs"].setdefault(j["id"],{"status":"pending","attempts":0})
            result=self.root/"results"/(j["id"]+".json")
            if result.exists():
                if json.loads(result.read_text())["job"]!=j:raise ValueError("result/config mismatch")
                r["status"]="done"
            elif r["status"]=="done":
                r["status"]="pending"
            elif retry and r["status"]=="failed":
                r.update(status="pending",attempts=0)
        self.save();reports(self.root,self.manifest)

    def save(self):atomic_json(self.statefile,self.state)

    def add(self, specs):
        """Validate the full batch and persist before publishing it to workers."""
        with self.lock:
            if not isinstance(specs, list) or not specs:
                raise ValueError("expected a nonempty JSON list of jobs")
            manifest = extend(self.manifest, specs)
            new = manifest[len(self.manifest):]
            if new:
                records = self.state["jobs"].copy()
                for job in new:
                    uid = job["id"]
                    if uid in records or (self.root/"results"/(uid+".json")).exists():
                        raise ValueError(f"existing job or result for {uid}")
                    records[uid] = {"status":"pending", "attempts":0}
                order = sorted(manifest, key=priority)
                state = dict(self.state, manifest=manifest, jobs=records,
                             order=[j["id"] for j in order])
                atomic_json(self.statefile, state)
                self.state, self.manifest, self.order = state, manifest, order
                self.by_id = {j["id"]:j for j in manifest}
                reports(self.root, manifest)
            return {"added":len(new), "skipped":len(specs)-len(new),
                    "total":len(manifest), "ids":[j["id"] for j in new]}

    def reap(self):
        now=time.time();changed=False
        for r in self.state["jobs"].values():
            if r["status"]=="leased" and r["expires"]<now:
                r["status"]="pending" if r["attempts"]<self.attempts else "failed"
                r["error"]="lease expired";changed=True
        if changed:self.save()

    def claim(self,p):
        with self.lock:
            self.reap()
            if p["revision"] not in self.compatible:
                raise ValueError("worker Git commit differs from coordinator; git pull/restart")
            name=p.get("name","")
            if not isinstance(name,str) or not name.strip() or not name.isprintable():
                raise ValueError("invalid worker name")
            machines=self.state["machines"]
            if "machine" not in p:
                # Reuse the prior key for a returning legacy hostname, preserving wins.
                for key, old in machines.items():
                    if old.get("client_id") == p.get("client_id") and p.get("client_id"):
                        name=key
                        break
                    if "machine" in old and key==f"machine{old['machine']}-{p.get('host')}":
                        name=key
                        break
                else:
                    if name in machines and machines[name].get("client_id")!=p.get("client_id"):
                        raise ValueError("name taken, choose a different --name")
            machines[name]=dict(p,name=name,display=p.get("display",p["name"]),seen=time.time())
            capable=p.get("study_v2") and p["revision"]==self.version
            pending=[j for j in self.order if self.state["jobs"][j["id"]]["status"]=="pending"
                     and (capable or j["suite"]!="study-v2")]
            if pending:
                j=pending[0];r=self.state["jobs"][j["id"]]
                claim=secrets.token_hex(16)
                r.update(status="leased",claim=claim,owner=name,expires=time.time()+self.lease,
                         attempts=r["attempts"]+1,progress={},started=time.time())
                self.save()
                return {"job":j,"claim":claim,"lease_seconds":self.lease}
            active=any(self.state["jobs"][j["id"]]["status"] in ("leased","pending") for j in self.manifest)
            self.save()
            return {"job":None,"finished":not active}

    def valid(self,p):
        r=self.state["jobs"].get(p.get("id"))
        if not r or r["status"]!="leased" or not hmac.compare_digest(r.get("claim",""),p.get("claim","")):
            return None
        return r

    def heartbeat(self,p):
        with self.lock:
            self.reap()
            r=self.valid(p)
            if r is None:return {"accepted":False}
            r["expires"]=time.time()+self.lease
            r["progress"]=p.get("progress",{})
            if r["owner"] in self.state["machines"]:self.state["machines"][r["owner"]]["seen"]=time.time()
            self.save()
            return {"accepted":True}

    def finish(self,p):
        with self.lock:
            self.reap()
            r=self.valid(p)
            if r is None:
                # Commit may have succeeded even if HTTP response was lost.
                old=self.state["jobs"].get(p.get("id"),{})
                return {"accepted":old.get("status")=="done","already_done":old.get("status")=="done"}
            j=self.by_id[p["id"]]
            if p.get("result") is not None:
                x=p["result"]
                if x.get("job")!=j or not x.get("eval") or abs(x["n_params"]-x["target_params"])>.01*x["target_params"]:
                    raise ValueError("invalid or incompatible result")
                if j.get("target_params") and x["target_params"]!=j["target_params"]:
                    raise ValueError("wrong study parameter target")
                if j["kind"]=="language":
                    for split in ("validation","test"):
                        score=x["eval"][split]
                        if not (score["perplexity"]>=1 and score["bits_per_char"]>=0 and score["scored_tokens"]>0):
                            raise ValueError("invalid character metrics")
                    if "device" not in x["env"]:raise ValueError("missing device")
                atomic_json(self.root/"results"/(j["id"]+".json"),x)
                r.update(status="done",finished=time.time(),progress={"phase":"done"})
                # Result is persisted before marking completion; startup repairs
                # state if interrupted mid-write.
                self.save();reports(self.root,self.manifest)
                print("DONE",j["id"],r.get("owner"),flush=True)
            elif p.get("release"):
                r.update(status="pending",attempts=max(0,r["attempts"]-1),error="worker stopped")
                self.save()
            else:
                r.update(status="pending" if r["attempts"]<self.attempts else "failed",
                         error=str(p.get("error","worker failure"))[-2000:])
                self.save()
                print("FAILED",j["id"],r["error"],flush=True)
            return {"accepted":True}

    def status(self):
        with self.lock:
            self.reap()
            return snapshot(self.state)


def submit(a):
    # Only the coordinator user has this local capability. Worker tokens stay separate.
    specs = study_specs(a.suite,a.pilot) if a.suite else json.loads(a.file.read_text())
    try:
        info = json.loads((a.dir/"submit.json").read_text())
    except FileNotFoundError:
        raise ValueError("start the updated coordinator first or check --dir") from None
    req = urllib.request.Request(info["url"]+"/add", data=json.dumps(specs).encode(),
             headers={"Authorization":"Bearer "+info["key"],"Content-Type":"application/json"})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=30) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"submission rejected ({exc.code}): {exc.read().decode()}") from exc
    print(f"Added {result['added']}, skipped {result['skipped']}, total {result['total']}")
    for uid in result["ids"]:
        print("  "+uid)


def serve(a):
    manifest=jobs(a.diagnostics)
    if a.smoke:
        # Tiny, separate end-to-end jobs for testing connectivity and uploads.
        selected=[j for j in manifest if j["task"]=="nested_notebook" and j["n"]==3 and j["m"]==16 and j["seed"]==0]
        manifest=[dict(j,id="smoke_"+j["arch"],group="core" if i<3 else "scaling",
                       setting="smoke",kind="smoke",n=3,m=4,batch=4,steps=2,train_len=8,
                       n_eval=4,eval_lens=[8,16],depth_eval=False,heavy=False)
                  for i,j in enumerate(selected)]
    q=Queue(a.dir,manifest,a.lease,a.attempts,a.retry_failed,
            json.loads(a.extra.read_text()) if a.extra else None)
    token=a.token or os.environ.get("STT_TOKEN") or secrets.token_urlsafe(24)
    if len(token)<16:raise ValueError("use a random token of at least 16 characters")
    submit_key=secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def auth(self):
            key = submit_key if self.path == "/add" else token
            return hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+key)
        def send_json(self,status,value):
            b=json.dumps(value,allow_nan=False).encode()
            self.send_response(status);self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(b)));self.end_headers();self.wfile.write(b)
        def do_GET(self):
            if not self.auth():return self.send_json(401,{"error":"unauthorized"})
            if self.path=="/status":return self.send_json(200,q.status())
            if self.path=="/summary":
                with q.lock:text=(q.root/"summary.md").read_text()
                return self.send_json(200,{"markdown":text})
            return self.send_json(404,{"error":"not found"})
        def do_POST(self):
            if not self.auth():return self.send_json(401,{"error":"unauthorized"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=32*1024*1024:raise ValueError("invalid request size")
                p=json.loads(self.rfile.read(n))
                method={"/claim":q.claim,"/heartbeat":q.heartbeat,"/finish":q.finish,"/add":q.add}.get(self.path)
                if method is None:return self.send_json(404,{"error":"not found"})
                result=method(p)
                if self.path=="/claim" and a.keep_workers and result.get("finished"):
                    result["finished"]=False
                return self.send_json(200,result)
            except (ValueError,KeyError,TypeError) as exc:return self.send_json(400,{"error":str(exc)})
        def log_message(self,*args):pass
    print(f"Coordinator {a.host}:{a.port}, commit {q.version[:10]}",flush=True)
    if not (a.token or os.environ.get("STT_TOKEN")):print(f"Generated session token (keep private): {token}",flush=True)
    print("Results:",q.root,"\n",q.status()["counts"],flush=True)
    server=ThreadingHTTPServer((a.host,a.port),Handler)
    endpoint=q.root/"submit.json"
    host,port=server.server_address
    if host=="0.0.0.0":host="127.0.0.1"
    try:
        with tempfile.NamedTemporaryFile(mode="w",dir=q.root,delete=False) as f:
            json.dump({"url":f"http://{host}:{port}", "key":submit_key}, f)
        Path(f.name).replace(endpoint)
        server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        server.server_close()
        endpoint.unlink(missing_ok=True)


def request(a,path,payload=None):
    token=a.token or os.environ.get("STT_TOKEN")
    if not token:raise ValueError("set STT_TOKEN or --token")
    req=urllib.request.Request(a.url.rstrip("/")+path,data=None if payload is None else json.dumps(payload).encode(),
                               headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=30) as f:return json.load(f)
    except urllib.error.HTTPError as e:
        if 400<=e.code<500:raise ValueError(f"coordinator error {e.code}: {e.read().decode()}") from e
        raise


def memory_gib():
    if sys.platform=="darwin":
        try:return int(subprocess.check_output(["sysctl","-n","hw.memsize"],text=True))/2**30
        except Exception:return 0
    if sys.platform=="win32":
        try:
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
                    ("total","available","page_total","page_available","virtual_total","virtual_available","extended")]
            m=MemoryStatus();m.length=ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):return m.total/2**30
        except Exception:return 0
    try:
        total=int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal:")))/2**20
        for p in [Path("/sys/fs/cgroup/memory.max"),Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")]:
            if p.exists():
                v=p.read_text().strip()
                if v.isdigit():total=min(total,int(v)/2**30)
        return total
    except Exception:return 0


def subprocess_cmd(jobfile,out,threads=1,microbatch=None,benchmark=0,device="cpu"):
    cmd=[sys.executable,str(ROOT/"code/final_train.py"),"--job",str(jobfile),"--out",str(out),"--threads",str(threads)]
    cmd+=["--device",device]
    if microbatch:cmd+=["--microbatch",str(microbatch)]
    if benchmark:cmd+=["--benchmark-steps",str(benchmark)]
    return cmd


def calibrate(a,root,ram):
    """Try a few worker counts using concurrent effective-batch training updates.
    Report measured aggregate optimizer steps/s; choose the best tested count."""
    cores=os.cpu_count() or 1
    cap=min(a.max_workers,max(1,cores//a.threads),max(1,int(ram//3)) if ram else 2)
    choices=sorted({1,min(2,cap),cap})
    template=next(j for j in jobs() if j["setting"]=="nested_notebook_n3_m16" and j["arch"]=="state" and j["seed"]==0)
    benchroot=root/"benchmark";benchroot.mkdir(parents=True,exist_ok=True)
    measurements=[]
    for n in choices:
        def bench(i):
            # Hold the workload constant across concurrency candidates;
            # memory cap separately protects dense HSTT runs.
            job=dict(template)
            p=benchroot/f"w{n}_{i}";p.mkdir(exist_ok=True)
            f=p/"job.json";atomic_json(f,job)
            with (p/"benchmark.log").open("w") as log:
                subprocess.run(subprocess_cmd(f,p,a.threads,a.microbatch,a.benchmark_steps),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            return json.loads((p/"benchmark.json").read_text())["seconds_per_step"]
        try:
            with concurrent.futures.ThreadPoolExecutor(n) as pool: timings=list(pool.map(bench,range(n)))
            throughput=sum(1/t for t in timings)
            measurements.append({"workers":n,"steps_per_second":throughput,"step_times":timings})
            print(f"benchmark {n} worker(s): {throughput:.2f} aggregate optimizer steps/s",flush=True)
        except subprocess.CalledProcessError:
            print(f"benchmark failed at {n} workers; check {benchroot}",flush=True)
    if not measurements:raise RuntimeError("all benchmarks failed")
    best=max(measurements,key=lambda r:r["steps_per_second"])
    atomic_json(root/"hardware.json",{"ram_gib":ram,"cpu_count":cores,"measurements":measurements,"selected":best})
    return best["workers"],best["steps_per_second"]


def worker(a):
    host=platform.node()
    label=(a.name or host.removesuffix(".local")).strip()
    if not label or not label.isprintable():
        raise ValueError("choose a printable --name")
    base=Path(a.dir).resolve()
    base.mkdir(parents=True,exist_ok=True)
    identity=base/"client_id"
    if not identity.exists():
        identity.write_text(secrets.token_hex(16))
    client=identity.read_text().strip()
    root=base/("worker_"+hashlib.sha256(client.encode()).hexdigest()[:16])
    root.mkdir(parents=True,exist_ok=True)
    ram=memory_gib()
    from final_train import resolve_device
    device=resolve_device(a.device)
    if a.workers=="auto":
        if device=="cpu":
            n,speed=calibrate(a,root,ram)
        else:
            n,speed=1,None
    else:
        n=int(a.workers);speed=None
        if n<1:raise ValueError("workers must be positive")
    profile={"device":device,"study_v2":True,"host":host,"client_id":client,"name":label,"revision":revision(),"workers":n,
             "ram_gib":ram,"steps_per_second":speed,"machine_type":platform.machine()}
    print(f"{label}: {n} worker(s), {device}, RAM {ram:.1f} GiB",flush=True)
    stop=threading.Event()
    def slot(i):
        while not stop.is_set():
            try:claim=request(a,"/claim",profile)
            except (OSError,TimeoutError) as e:
                print(f"coordinator unavailable: {e}; retrying",flush=True);stop.wait(10);continue
            if not claim.get("job"):
                if claim.get("finished"):return
                stop.wait(5);continue
            job,lease=claim["job"],claim["claim"]
            d=root/job["id"];d.mkdir(exist_ok=True)
            jf=d/"job.json"
            if jf.exists() and json.loads(jf.read_text())!=job:raise ValueError(f"local job mismatch: {d}")
            atomic_json(jf,job)
            msg={"id":job["id"],"claim":lease}
            result_path=d/"result.json"
            print(f"START {job['id']} slot={i}",flush=True)
            if not result_path.exists():
                microbatch=a.microbatch
                if microbatch is None and job["arch"]=="stack":
                    # Empirical local benchmark at T=161: peak RSS roughly
                    # 0.75/1.1/1.7 GiB at 16/32/64. Leave system/other-worker headroom.
                    share=ram/n if ram else 2.
                    microbatch=64 if share>=3.5 else 32 if share>=2.5 else 16 if share>=1.5 else 8
                with (d/"train.log").open("a") as f:
                    proc=subprocess.Popen(subprocess_cmd(jf,d,a.threads,microbatch,device=a.device),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                    next_beat=0
                    while proc.poll() is None:
                        if stop.is_set():
                            proc.terminate()
                            try:proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:proc.kill();proc.wait()
                            try:request(a,"/finish",{**msg,"release":True})
                            except (OSError,ValueError):pass
                            return
                        if time.monotonic()>=next_beat:
                            progress={}
                            try:progress=json.loads((d/"progress.json").read_text())
                            except (FileNotFoundError,json.JSONDecodeError):pass
                            try:
                                response=request(a,"/heartbeat",{**msg,"progress":progress})
                                if not response["accepted"]:
                                    proc.terminate()
                                    try:proc.wait(timeout=10)
                                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                                    break
                            except (OSError,TimeoutError):pass
                            next_beat=time.monotonic()+min(15,claim["lease_seconds"]/3)
                        stop.wait(1)
                    rc=proc.wait()
            else:rc=0
            if rc==0 and result_path.exists():
                payload={**msg,"result":json.loads(result_path.read_text())}
            else:
                payload={**msg,"error":f"exit {rc}; log {d/'train.log'}"}
            # If upload fails, keep durable local result and retry; never
            # request more work before attempting to acknowledge this job.
            while not stop.is_set():
                try:
                    response=request(a,"/finish",payload)
                    print(f"{'DONE' if rc==0 else 'FAIL'} {job['id']} accepted={response['accepted']}",flush=True)
                    break
                except (OSError,TimeoutError):stop.wait(10)
    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        fs=[pool.submit(slot,i) for i in range(n)]
        try:
            for f in concurrent.futures.as_completed(fs):f.result()
        except KeyboardInterrupt:
            stop.set()
        finally:stop.set()


def status(a):
    remote = (lambda path: request(a, path)) if a.url else None
    try:
        monitor(a.dir or ROOT/".cache/final_coordinator", a.watch, remote,
                raw=a.json, summary=a.summary, no_color=a.no_color)
    except KeyboardInterrupt:
        pass
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    s=sub.add_parser("serve")
    s.add_argument("--dir",default=str(ROOT/".cache/final_coordinator"));s.add_argument("--host",default="127.0.0.1")
    s.add_argument("--prompt-token",action="store_true",help="read existing token privately before serving")
    s.add_argument("--port",type=int,default=8765);s.add_argument("--token");s.add_argument("--diagnostics",action="store_true")
    s.add_argument("--lease",type=int,default=900);s.add_argument("--attempts",type=int,default=3)
    s.add_argument("--retry-failed",action="store_true")
    s.add_argument("--keep-workers",action="store_true",help="keep workers polling when the queue empties")
    add=sub.add_parser("add", help="submit extra runs on the coordinator computer")
    source=add.add_mutually_exclusive_group(required=True)
    source.add_argument("--file",type=Path)
    source.add_argument("--suite",choices=["language","sizes","both"])
    add.add_argument("--pilot",action="store_true",help="submit seed 0 only")
    add.add_argument("--dir",type=Path,default=ROOT/".cache/final_coordinator")
    s.add_argument("--extra",type=Path,help="append matched runs from a JSON list on startup")
    s.add_argument("--smoke",action="store_true",help="six tiny test jobs; requires separate --dir")
    w=sub.add_parser("worker")
    w.add_argument("--device",choices=["auto","cuda","mps","cpu"],default="auto")
    w.add_argument("--name",help="leaderboard name (defaults to hostname)");w.add_argument("--url",required=True)
    w.add_argument("--token");w.add_argument("--dir",default=str(ROOT/".cache/final_workers"))
    w.add_argument("--workers",default="auto");w.add_argument("--max-workers",type=int,default=4)
    w.add_argument("--threads",type=int,default=1);w.add_argument("--microbatch",type=int)
    w.add_argument("--benchmark-steps",type=int,default=8)
    st=sub.add_parser("status", help="live dashboard (local queue by default)")
    source=st.add_mutually_exclusive_group()
    source.add_argument("--url", help="remote coordinator URL")
    source.add_argument("--dir", type=Path, help="local coordinator directory")
    st.add_argument("--token")
    st.add_argument("--json", action="store_true", help="print raw status instead of the dashboard")
    st.add_argument("--no-color", action="store_true")
    st.add_argument("--watch",type=int,default=0);st.add_argument("--summary",action="store_true")
    a=p.parse_args()
    if a.command=="serve":
        if a.lease<30 or a.attempts<1:p.error("lease >=30 seconds and attempts >=1")
        if a.smoke and (a.dir==str(ROOT/".cache/final_coordinator") or a.diagnostics or a.extra):
            p.error("--smoke requires a separate --dir and cannot use --diagnostics")
        if a.prompt_token:
            from getpass import getpass
            a.token=getpass("Existing coordinator token: ").strip()
            if not a.token:p.error("missing existing token")
        serve(a)
    elif a.command=="add":
        if a.pilot and not a.suite:p.error("--pilot requires --suite")
        try:submit(a)
        except (OSError, ValueError) as exc:p.error(str(exc))
    elif a.command=="worker":
        if min(a.threads,a.max_workers,a.benchmark_steps)<1:p.error("positive worker settings required")
        worker(a)
    else:
        if a.watch<0:p.error("--watch must be nonnegative")
        status(a)


if __name__=="__main__":main()
