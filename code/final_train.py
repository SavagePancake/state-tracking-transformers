"""Train/evaluate one immutable final-suite job; can resume after interruption.
Use distributed.py to schedule jobs instead of invoking this module directly."""
import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from final_tasks import make_task, NotebookControl
from models import build_model, set_scan
from tasks import IGNORE
from language import Shakespeare, PositionEmbedding, score_text


def resolve_device(requested):
    available = {"cuda":torch.cuda.is_available(),
                 "mps":hasattr(torch.backends,"mps") and torch.backends.mps.is_available(),
                 "cpu":True}
    if requested=="auto":
        return next(k for k,v in available.items() if v)
    if not available.get(requested):
        raise ValueError(f"{requested} unavailable in this PyTorch installation")
    return requested

ARCHS = ("base", "lstm", "deltaproduct", "hybrid", "state", "stack")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    torch.save(value,tmp)
    tmp.replace(path)


def task_from(job, **kw):
    if job["task"]=="shakespeare":return Shakespeare()
    params = dict(n=job.get("n",3),m=job.get("m",16),V=job.get("V",8),depth=job.get("depth",8))
    params.update(kw)
    return make_task(job["task"],**params)


def fields_for(task):
    return task.fields() if hasattr(task,"fields") else None


def make_model(arch, task, **kw):
    return build_model(arch,task.vocab,task.n_out,fields=fields_for(task),**kw)


def count(arch, task, **kw):
    return sum(p.numel() for p in make_model(arch,task,**kw).parameters())


def matched_width(arch, task, target=None):
    """Same width-first search as the uploaded matched rerun, then tune FFN.
    LSTM uses width 64 and nearest integer hidden size."""
    target = target or count("deltaproduct",task)
    if arch=="lstm":
        hidden=min(range(40,240 if target>300000 else 200),key=lambda h:abs(count(arch,task,hidden=h)-target))
        kw={"hidden":hidden}
    else:
        d=min(range(32,181 if target>300000 else 129,4),key=lambda d:abs(count(arch,task,d=d)-target))
        kw={"d":d}
        n=count(arch,task,**kw)
        if abs(n-target)>.01*target:
            # For two MLPs, each additional FF feature adds 2*(2d+1) params.
            ff=max(d,min(8*d,round(4*d+(target-n)/(2*(2*d+1)))))
            kw["d_ff"]=ff
    n=count(arch,task,**kw)
    if abs(n-target)>.01*target:
        raise ValueError(f"cannot match {arch}: {n} vs {target}")
    return kw,n,target


def sample(task, n, length, rng):
    if isinstance(task,Shakespeare):return task.batch(n,length,rng)
    if hasattr(task,"sample_full"):
        x,y,info=task.sample_full(n,length,rng)
    else:
        x,y=task.sample(n,length,rng); info={}
    tok=torch.as_tensor(np.concatenate([np.full((n,1),task.bos),x],1),dtype=torch.long)
    return tok,torch.as_tensor(y,dtype=torch.long),info


def eval_batch(job, length, mode, requested=128):
    setup=job.get("n",3)*job.get("m",16) if job["task"] in ("notebook","nested_notebook") else 0
    T=1+setup+length
    # Bound quadratic attention and cubic dense soft-stack work per batch.
    if job["arch"]=="stack" and mode=="soft":
        # No gradients: only one dense predecessor matrix is live at a
        # time. A quadratic batch budget is sufficient for eval memory.
        budget=max(1, min(64,int(16*(320/T)**2)))
    else:
        budget=max(1, int(64*(256/T)**2))
    return min(requested,budget)


@torch.no_grad()
def evaluate(model, task, length, n_eval, seed, bs, mode=None):
    rng=np.random.default_rng(seed)
    model.eval()
    total=correct=last_correct=all_correct=0
    pos_n=np.zeros(length,np.int64); pos_hit=np.zeros_like(pos_n)
    depth_counts={}
    post_pop=[0,0]
    split={"distinct":0,"distinct_correct":0,"tracking_err":0,"lookup_err":0,
           "unique_target":0,"unique_target_correct":0,"non_candidate_errors":0}
    stack_actions={}
    for off in range(0,n_eval,bs):
        b=min(bs,n_eval-off)
        tok,lab,info=sample(task,b,length,rng)
        pred=model(tok.to(next(model.parameters()).device),stack_mode=mode)[:,1:].argmax(-1).cpu()
        mask=lab!=IGNORE
        hit=(pred==lab)&mask
        assert mask.any(1).all(), "every sequence must have a scored position"
        correct+=int(hit.sum()); total+=int(mask.sum())
        last=mask.shape[1]-1-mask.flip(1).long().argmax(1)
        last_correct+=int(hit[torch.arange(b),last].sum())
        all_correct+=int((hit|~mask).all(1).sum())
        p=pred[:,-length:].numpy(); h=hit[:,-length:].numpy(); scored=mask[:,-length:].numpy()
        pos_hit+=h.sum(0); pos_n+=scored.sum(0)
        if "cand" in info:
            cand=info["cand"]; top=info["top"]
            distinct=(np.diff(np.sort(cand,axis=-1),axis=-1)!=0).all(-1)&scored
            is_candidate=(p[...,None]==cand).any(-1)
            true=np.take_along_axis(cand,top[...,None],axis=-1)
            unique=((cand==true).sum(-1)==1)&scored
            split["distinct"]+=int(distinct.sum())
            split["distinct_correct"]+=int((distinct&h).sum())
            split["tracking_err"]+=int((distinct&~h&is_candidate).sum())
            split["lookup_err"]+=int((distinct&~h&~is_candidate).sum())
            split["unique_target"]+=int(unique.sum())
            split["unique_target_correct"]+=int((unique&h).sum())
            split["non_candidate_errors"]+=int((scored&~h&~is_candidate).sum())
        if "depth" in info:
            for d in np.unique(info["depth"]):
                m=(info["depth"]==d)&scored
                a=depth_counts.setdefault(str(int(d)),[0,0])
                a[0]+=int((h&m).sum()); a[1]+=int(m.sum())
        if "after_pop" in info:
            m=info["after_pop"]&scored
            post_pop[0]+=int((h&m).sum());post_pop[1]+=int(m.sum())
        if "actions" in info:
            for i,blk in enumerate(getattr(model,"blocks",[])):
                if hasattr(blk,"stack"):
                    p_act=blk.stack.last_actions[:,-length:].argmax(-1).cpu().numpy()
                    a=stack_actions.setdefault(str(i),[0,0])
                    a[0]+=int((p_act==info["actions"]).sum());a[1]+=p_act.size
    out={"token_acc":correct/total,"last_acc":last_correct/n_eval,"sequence_acc":all_correct/n_eval,
         "n_eval":n_eval,"scored_tokens":total,
         "pos_acc":[round(float(k/n),5) if n else None for k,n in zip(pos_hit,pos_n)],
         "pos_counts":pos_n.tolist()}
    if split["distinct"] or split["unique_target"] or "cand" in info: out["split"]=split
    if depth_counts: out["depth_counts"]={d:{"correct":a,"count":n,"acc":a/n if n else None} for d,(a,n) in depth_counts.items()}
    if post_pop[1]: out["post_pop_acc"]=post_pop[0]/post_pop[1];out["post_pop_count"]=post_pop[1]
    if stack_actions: out["stack_action_acc"]={k:a/n for k,(a,n) in stack_actions.items()}
    model.train()
    return out


def training_step(model, task, opt, length, batch, microbatch, rng):
    tok,lab,_=sample(task,batch,length,rng)
    denom=int((lab!=IGNORE).sum())
    device=next(model.parameters()).device
    tok,lab=tok.to(device),lab.to(device)
    opt.zero_grad(set_to_none=True)
    loss_value=0.
    for start in range(0,batch,microbatch):
        logits=model(tok[start:start+microbatch])
        if not isinstance(task,Shakespeare):logits=logits[:,1:]
        loss=F.cross_entropy(logits.reshape(-1,task.n_out),lab[start:start+microbatch].reshape(-1),
                             ignore_index=IGNORE,reduction="sum")/denom
        loss.backward()
        loss_value+=float(loss.detach())
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.step()
    return loss_value


def train(job, out, threads=1, microbatch=None, benchmark_steps=0, weights=None, device="cpu"):
    device=resolve_device(device)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(threads)
    torch.manual_seed(job["seed"])
    rng=np.random.default_rng(job["seed"])
    set_scan("factored")
    task=task_from(job)
    kw,n_params,target=matched_width(job["arch"],task,job.get("target_params"))
    # Width search instantiates disposable models; do not consume the actual
    # initialization random stream (same seed semantics as original runs).
    torch.manual_seed(job["seed"])
    stack_mode=job.get("stack_mode","soft")
    model=make_model(job["arch"],task,**kw,stack_mode=stack_mode)
    batch=job.get("batch",64);steps=job.get("steps",3000);L=job.get("train_len",32)
    lm=isinstance(task,Shakespeare)
    if lm:model.emb=PositionEmbedding(model.emb,L)
    model.to(device)
    if microbatch is None:
        # Keep effective batch and the objective identical. Cap the stack's
        # dense differentiable predecessor graph via gradient accumulation.
        total=L+1+(job.get("n",3)*job.get("m",16) if job["task"] in ("notebook","nested_notebook") else 0)
        microbatch=min(batch,64 if total<=100 else 32) if job["arch"]=="stack" else batch
    microbatch=min(batch,microbatch)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
    warm=200
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/warm)*.5*(1+math.cos(math.pi*min(s,steps)/steps)))
    if benchmark_steps:
        # Calibrate complete effective-batch optimizer updates, not tiny forwards.
        ts=[]
        for i in range(benchmark_steps+2):
            t=time.perf_counter()
            training_step(model,task,opt,L,batch,microbatch,rng)
            if i>=2:ts.append(time.perf_counter()-t)
        return {"seconds_per_step":float(np.median(ts)),"n_params":n_params,"microbatch":microbatch,
                "steps":benchmark_steps,"job":job}
    ckpt=out/"checkpoint.pt";result=out/"result.json"; progress=out/"progress.json"
    if result.exists():
        previous=json.loads(result.read_text())
        if previous["job"]!=job: raise ValueError("result job mismatch")
        return previous
    log=[];start=0;elapsed=0.; train_seconds=None
    if ckpt.exists() and not weights:
        # Only load checkpoint created locally by this job.
        state=torch.load(ckpt,map_location="cpu",weights_only=False)
        if state["job"]!=job or state["width"]!=kw: raise ValueError("checkpoint specification mismatch")
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);sched.load_state_dict(state["scheduler"])
        rng.bit_generator.state=state["numpy_rng"];torch.set_rng_state(state["torch_rng"])
        start=state["step"];log=state["log"];elapsed=state["elapsed"];train_seconds=state.get("train_seconds")
    elif weights:
        # Explicit user-supplied trusted matched weights, evaluation only.
        state=torch.load(weights,map_location="cpu",weights_only=True)
        model.load_state_dict(state.get("model",state));start=steps
    t0=time.monotonic()
    def checkpoint(step):
        atomic_torch(ckpt,{"job":job,"width":kw,"model":model.state_dict(),"optimizer":opt.state_dict(),
                           "scheduler":sched.state_dict(),"numpy_rng":rng.bit_generator.state,
                           "torch_rng":torch.get_rng_state(),"step":step,"log":log,
                           "elapsed":elapsed+time.monotonic()-t0,"train_seconds":train_seconds})
    for step in range(start+1,steps+1):
        loss=training_step(model,task,opt,L,batch,microbatch,rng);sched.step()
        if step==1 or step%250==0 or step==steps:
            score=score_text(model,task.val[:4097],L,32) if lm else evaluate(model,task,L,min(256,job.get("n_eval",512)),10000+step,eval_batch(job,L,stack_mode),
                           mode=stack_mode if job["arch"]=="stack" else None)
            log.append({"step":step,"loss":loss,"acc":score["token_acc"],"time":elapsed+time.monotonic()-t0})
            print(f"{job['id']} step {step}/{steps}: {score['token_acc']:.4f}",flush=True)
            atomic_json(progress,{"phase":"train","step":step,"steps":steps,"accuracy":score["token_acc"]})
            if step==steps:train_seconds=elapsed+time.monotonic()-t0
            checkpoint(step)
    if train_seconds is None and not weights: train_seconds=elapsed
    lengths=job.get("eval_lens",[32,64,128,256] if "notebook" in job["task"] or job["task"]=="nested_return" else [32,64,128])
    modes=["soft","hard"] if job["arch"]=="stack" else [None]
    results={};hard={}; depth_results={}
    if lm:
        atomic_json(progress,{"phase":"eval","step":steps,"steps":steps})
        results={"validation":score_text(model,task.val,L,32),"test":score_text(model,task.test,L,32)}
        modes=[]
    for mode in modes:
        for length in lengths:
            atomic_json(progress,{"phase":"eval","length":length,"mode":mode,"step":steps,"steps":steps})
            n=job.get("n_eval",512) if length<=256 else job.get("long_n_eval",128)
            r=evaluate(model,task,length,n,12345+length,eval_batch(job,length,mode),mode)
            (hard if mode=="hard" else results)[str(length)]=r
            print(f"{job['id']} {mode or 'default'} len={length}: {r['token_acc']:.4f}",flush=True)
    if job["task"] in ("dyck","nested_return","nested_notebook") and job.get("depth_eval",True):
        # Fixed total stream length isolates nesting depth. Separate from main
        # length sweep; HSTT uses exact hard inference for the depth stress test.
        for d in job.get("eval_depths",[1,2,4,8,16,32,64]):
            length=job.get("depth_eval_len",256)
            atomic_json(progress,{"phase":"depth_eval","depth":d,"step":steps,"steps":steps})
            dt=task_from(job,depth=d,exact_depth=True)
            mode="hard" if job["arch"]=="stack" else None
            depth_results[str(d)]=evaluate(model,dt,length,job.get("depth_n_eval",128),22222+d,
                                           eval_batch(job,length,mode),mode)
    controls={}
    if job.get("kind")=="long" and job["task"]=="notebook":
        for control in ("identity","inverse_pairs"):
            ct=NotebookControl(job["m"],job.get("V",8),control)
            controls[control]={}
            for length in (256,1024):
                atomic_json(progress,{"phase":"state_diagnostic","control":control,"length":length,"step":steps,"steps":steps})
                controls[control][str(length)]=evaluate(model,ct,length,job.get("long_n_eval",128),
                    33333+length,eval_batch(job,length,None))
    output={"job":job,"args":{"task":job["task"],"arch":job["arch"],"seed":job["seed"],**kw},
            "task":task.name,"n_params":n_params,"target_params":target,"width":kw,
            "train_log":log,"eval":results,"eval_hard":hard,"depth_eval":depth_results,
            "depth_eval_mode":"hard" if job["arch"]=="stack" else "default","state_diagnostics":controls,
            "train_time_s":train_seconds,"total_time_s":elapsed+time.monotonic()-t0,
            "effective_batch":batch,"microbatch":microbatch,"env":{"device":device,"host":platform.node(),"cpu":platform.machine(),
            "torch":str(torch.__version__),"threads":threads,"python":platform.python_version()}}
    atomic_json(result,output)
    atomic_json(progress,{"phase":"done","step":steps,"steps":steps})
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--microbatch",type=int)
    p.add_argument("--benchmark-steps",type=int,default=0)
    p.add_argument("--device",choices=["auto","cpu","cuda","mps"],default="auto")
    p.add_argument("--weights",help="trusted matched model state_dict; evaluate without training")
    a=p.parse_args()
    if a.threads<1 or (a.microbatch is not None and a.microbatch<1):p.error("positive thread and microbatch counts required")
    job=json.loads(a.job.read_text())
    device=resolve_device(a.device)
    print("Training device:",device,flush=True)
    try:
        result=train(job,a.out,a.threads,a.microbatch,a.benchmark_steps,a.weights,device)
    except (RuntimeError,NotImplementedError) as exc:
        if a.device!="auto" or device=="cpu":raise
        print(f"{device} failed: {exc}. Resuming on CPU.",flush=True)
        result=train(job,a.out,a.threads,a.microbatch,a.benchmark_steps,a.weights,"cpu")
    if a.benchmark_steps: atomic_json(a.out/"benchmark.json",result)

if __name__=="__main__":main()
