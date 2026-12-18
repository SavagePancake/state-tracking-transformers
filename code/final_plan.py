"""Immutable, priority-ordered final experiment manifest and reporting."""
import csv
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ARCHS=("base","lstm","deltaproduct","hybrid","state","stack")
NAMES={"base":"Transformer","lstm":"LSTM","deltaproduct":"DeltaProduct","hybrid":"DP + Transformer","state":"STT","stack":"HSTT"}


def setting(task,n=3,m=16):
    if task=="notebook":return f"notebook_m{m}" if n==3 else f"notebook_n{n}_m{m}"
    if task=="nested_notebook":return f"nested_notebook_n{n}_m{m}"
    return task


def baseline_rows():
    """Use committed matched CSV, not incompatible original-width runs.
    JSONs are only partially available in the archive, but CSV covers all 108."""
    path=ROOT/"match_params"/"matched_runs_1.csv"
    with path.open() as fh:
        return [r for r in csv.DictReader(fh) if r["arch"] in ARCHS]


def jobs(diagnostics=False):
    base=baseline_rows()
    completed={(r["setting"],r["arch"],int(r["seed"])) for r in base}
    if len(completed)!=72:
        raise RuntimeError(f"expected 72 relevant parameter-matched baseline runs, found {len(completed)}")
    result=[]
    def add(group,task,priority,arches=ARCHS,n=3,m=16,diagnostic=False):
        st=setting(task,n,m)
        for seed in range(3):
            for arch in arches:
                if not diagnostic and (st,arch,seed) in completed:continue
                kind=diagnostic if diagnostic else "main"
                job={"id":f"{st}_{arch}_s{seed}_{kind}_v1","setting":st,"task":task,"arch":arch,
                     "seed":seed,"n":n,"m":m,"V":8,"depth":8,"group":group,"priority":priority,
                     "steps":3000,"batch":64,"train_len":32,"n_eval":512,"suite":"matched-v1","kind":kind}
                if diagnostic=="long":
                    job.update(eval_lens=[32,64,128,256,512,1024,2048,4096],long_n_eval=128)
                elif diagnostic=="depth":
                    job.update(eval_lens=[32,64,128])
                job["heavy"]=arch=="stack" and (task in ("notebook","nested_notebook")) and n*m>=48
                result.append(job)
    # A: highest-priority paper comparisons (all seeds of a comparison before
    # moving down to the next, with seed 0 of every model first).
    add("core","nested_notebook",1,n=3,m=16)
    add("core","nested_return",2)
    add("core","notebook",3,("hybrid","stack"),m=16)
    if diagnostics:
        for m in (4,16,32):add("core","notebook",4,("state",),m=m,diagnostic="long")
    for m in (4,32):add("core","notebook",5,("hybrid","stack"),m=m)
    for task in ("parity","s3","dyck"):add("core",task,6,("hybrid","stack"))
    if diagnostics:add("core","dyck",7,("base","lstm","deltaproduct","state"),diagnostic="depth")
    # B: only scaling experiments. Independent of group A.
    for priority,n,m in ((1,3,4),(2,3,32),(3,5,16)):
        add("scaling","nested_notebook",priority,n=n,m=m)
    for priority,n in ((4,5),(5,8)):
        add("scaling","notebook",priority,n=n,m=16)
    return sorted(result,key=lambda j:(j["group"],j["priority"],j["seed"],j["setting"],ARCHS.index(j["arch"])))


def priority(job):
    # Keep the original job dictionaries immutable for leases and checkpoints.
    return job["priority"] + (7 if job["group"] == "scaling" else 0)


def study_specs(suite, pilot=False):
    names = {"language":["shakespeare"], "sizes":["notebook250","notebook500"],
             "both":["shakespeare","notebook250","notebook500"]}[suite]
    return [dict(study=name,seed=seed,arch=arch) for seed in range(1 if pilot else 3)
            for name in names for arch in ARCHS]


def study_job(spec):
    name, seed, arch = spec["study"],spec.get("seed"),spec.get("arch")
    targets = {"shakespeare":120000,"notebook250":250000,"notebook500":500000}
    if (set(spec)!={"study","seed","arch"} or name not in targets or arch not in ARCHS
            or type(seed) is not int or seed not in range(3)):
        raise ValueError("invalid study, seed or architecture")
    lm = name=="shakespeare"
    setting_name = "tiny_shakespeare_char64" if lm else f"notebook_m16_{targets[name]//1000}k"
    return dict(id=f"{setting_name}_{arch}_s{seed}_v2",task="shakespeare" if lm else "notebook",
                setting=setting_name, arch=arch, seed=seed, group="extra", suite="study-v2",
                kind="language" if lm else "size", target_params=targets[name],
                priority=13+seed*3+list(targets).index(name),steps=3000,
                batch=32 if lm else 64, train_len=64 if lm else 32, n_eval=512,
                n=3,m=16,V=8,depth=8,heavy=arch=="stack")


def extend(manifest, specs):
    """Append new matched runs only. IDs and settings are derived, never supplied."""
    result = list(manifest)
    existing = {j["id"]: j for j in result}
    archived = {(r["setting"], r["arch"], int(r["seed"])) for r in baseline_rows()}
    templates = {j["task"]: j for j in manifest if j["kind"] == "main"}
    if not isinstance(specs, list):
        raise ValueError("extra runs must be a JSON list")
    for spec in specs:
        if isinstance(spec,dict) and "study" in spec:
            j = study_job(spec)
            if j["id"] not in existing:
                result.append(j)
                existing[j["id"]] = j
            elif existing[j["id"]] != j:
                raise ValueError("conflicting study configuration")
            continue
        if not isinstance(spec, dict) or set(spec) - {"task","arch","seed","n","m","priority"}:
            raise ValueError("invalid extra job fields")
        task, arch = spec.get("task"), spec.get("arch")
        seed, rank = spec.get("seed"), spec.get("priority", 13)
        n, m = spec.get("n",3), spec.get("m",16)
        if task not in templates or arch not in ARCHS:
            raise ValueError("unknown task or architecture")
        if any(type(x) is not int for x in (seed,rank,n,m)) or not (0 <= seed < 2**32 and rank >= 1 and n >= 3 and m >= 1):
            raise ValueError("invalid seed, priority, notebook count or key count")
        if "notebook" not in task and ("n" in spec or "m" in spec):
            raise ValueError("n and m apply only to notebook tasks")
        st = setting(task,n,m)
        if (st,arch,seed) in archived:
            raise ValueError("already in matched baseline CSV")
        uid = f"{st}_{arch}_s{seed}_main_v1"
        j = dict(templates[task], id=uid, setting=st, arch=arch, n=n, m=m,
                 group="extra", priority=rank, seed=seed,
                 heavy=arch=="stack" and "notebook" in task and n*m>=48)
        if uid in existing:
            if existing[uid] != j:
                raise ValueError(f"cannot replace existing job {uid}")
            continue
        result.append(j)
        existing[uid] = j
    return result


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");tmp.replace(path)


def atomic_text(path,text):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(text);tmp.replace(path)


def atomic_csv(path,rows,fields):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
    tmp.replace(path)


def beyond(record, train_len=32):
    acc=record["pos_acc"][train_len:];counts=record.get("pos_counts",[1]*len(record["pos_acc"]))[train_len:]
    pairs=[(v,n) for v,n in zip(acc,counts) if v is not None and n]
    total=sum(n for _,n in pairs)
    return sum(v*n for v,n in pairs)/total if total else None


def result_row(result,mode="primary"):
    job=result["job"]
    evals=result["eval_hard"] if mode=="hard" else result["eval"]
    longest=max(map(int,evals));record=evals[str(longest)]
    return {"setting":job["setting"],"arch":job["arch"],"seed":job["seed"],"n_params":result["n_params"],
            "longest":longest,"acc_train_len":evals[str(job["train_len"])]["token_acc"],
            "acc_beyond":beyond(record,job["train_len"]),"last_acc":record["last_acc"],
            "source":"new","mode":mode,"kind":job["kind"],"group":job["group"],"priority":job["priority"],
            "id":job["id"],"train_time_min":result["train_time_s"]/60 if result["train_time_s"] is not None else None}


def reports(root,manifest):
    """Regenerate atomic reports as individual result uploads arrive.
    Baseline CSV values are already fractions, not percentages."""
    root=Path(root)
    rows=[]
    language=[]
    for r in baseline_rows():
        rows.append({**r,"source":"matched baseline","mode":"primary","kind":"main","group":"core",
                     "priority":0,"id":f"{r['setting']}_{r['arch']}_s{r['seed']}_baseline"})
    for j in manifest:
        path=root/"results"/(j["id"]+".json")
        if not path.exists():continue
        r=json.loads(path.read_text())
        if j["kind"]=="language":
            val,test=r["eval"]["validation"],r["eval"]["test"]
            language.append(dict(arch=j["arch"],seed=j["seed"],params=r["n_params"],
                device=r["env"]["device"],val_ppl=val["perplexity"],test_ppl=test["perplexity"],
                test_bpc=test["bits_per_char"],characters=test["scored_tokens"]))
            continue
        rows.append(result_row(r))
        if r.get("eval_hard"):rows.append(result_row(r,"hard"))
    fields=["id","group","priority","kind","setting","arch","mode","seed","n_params","longest","acc_train_len",
            "acc_beyond","last_acc","train_time_min","source"]
    atomic_csv(root/"runs.csv",rows,fields)
    planned = {}
    for row in [*rows, *manifest]:
        planned.setdefault((row["setting"],row["arch"],row["kind"]),set()).add(int(row["seed"]))
    grouped={}
    for r in rows:
        k=(r["setting"],r["arch"],r["mode"],r["kind"],int(r["longest"]))
        grouped.setdefault(k,[]).append(r)
    # Result presentation priority, even if historical results already exist.
    order={}
    for j in manifest:
        key=(j["setting"],j["kind"])
        order[key]=min(order.get(key,float("inf")),priority(j))
    summaries=[]
    for (st,arch,mode,kind,longest),rs in grouped.items():
        def mean(k):
            v=[float(r[k]) for r in rs if r.get(k) not in (None,"")]
            return statistics.mean(v) if v else None
        summaries.append({"setting":st,"arch":arch,"mode":mode,"kind":kind,"longest":longest,
                          "seeds":len({int(r["seed"]) for r in rs}),"acc_train_len":mean("acc_train_len"),
                          "acc_beyond":mean("acc_beyond"),"last_acc":mean("last_acc"),"n_params":mean("n_params")})
    summaries.sort(key=lambda r:(order.get((r["setting"],r["kind"]),float("inf")),r["setting"],ARCHS.index(r["arch"]),r["mode"]))
    atomic_csv(root/"summary.csv",summaries,["setting","arch","mode","kind","longest","seeds","n_params","acc_train_len","acc_beyond","last_acc"])
    lines=["# Final suite: live results","",
           "Mean accuracies over completed seeds only. Primary HSTT = soft inference; hard results separate.",
           "Matched baselines are from the uploaded CSV; long diagnostics do not overwrite main results.","",
           "| Setting | Model | Mode | Seeds | Longest | Train length | Beyond train | Last |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    def pct(x):return "—" if x is None else f"{100*x:.1f}%"
    for r in summaries:
        st=r["setting"]+(" ("+r["kind"]+")" if r["kind"]!="main" else "")
        target=len(planned[r["setting"],r["arch"],r["kind"]])
        lines.append(f"| {st} | {NAMES[r['arch']]} | {r['mode']} | {r['seeds']}/{target} | {r['longest']} | {pct(r['acc_train_len'])} | {pct(r['acc_beyond'])} | {pct(r['last_acc'])} |")
    if any(j["kind"]=="size" for j in manifest):
        lines.extend(["","## Notebook · 3 notebooks, 16 keys · beyond training length","",
                      "| Model | Original (~120k) | 250k | 500k |","|---|---:|---:|---:|"])
        for arch in ARCHS:
            values=[]
            for setting_name in ("notebook_m16","notebook_m16_250k","notebook_m16_500k"):
                row=next((r for r in summaries if r["setting"]==setting_name and r["arch"]==arch
                          and r["mode"]=="primary" and r["kind"] in ("main","size")),None)
                values.append(f"{pct(row['acc_beyond'])} ({row['seeds']} seeds)" if row else "—")
            lines.append("| "+NAMES[arch]+" | "+" | ".join(values)+" |")
    if language:
        atomic_csv(root/"language.csv",language,list(language[0]))
        lines.extend(["","## Tiny Shakespeare · character prediction (lower is better)","",
                      "| Model | Seeds | Validation PPL | Test PPL | Test SD | Bits/char |",
                      "|---|---:|---:|---:|---:|---:|"])
        for arch in ARCHS:
            group=[row for row in language if row["arch"]==arch]
            if not group:continue
            test=[row["test_ppl"] for row in group]
            sd=f"{statistics.stdev(test):.3f}" if len(test)>1 else "—"
            val=statistics.mean(row["val_ppl"] for row in group)
            bpc=statistics.mean(row["test_bpc"] for row in group)
            lines.append(f"| {NAMES[arch]} | {len(group)} | {val:.3f} | {statistics.mean(test):.3f} | {sd} | {bpc:.3f} |")
    atomic_text(root/"summary.md","\n".join(lines)+"\n")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostics",action="store_true")
    p.add_argument("--out",type=Path,default=Path("final_jobs.json"))
    a=p.parse_args()
    js=jobs(a.diagnostics);atomic_json(a.out,js)
    for g in ("core","scaling"):print(g,sum(j["group"]==g for j in js))
