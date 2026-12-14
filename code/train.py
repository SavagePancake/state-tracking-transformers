"""Train one (architecture, task, seed) and write a JSON result.

python train.py --task parity --arch state --seed 0 --out results/
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from models import SeqModel
from tasks import TASKS, make_batch


def evaluate(model, task, length, n_seq, rng, stack_mode=None, bs=128):
    model.eval()
    correct = total = last_correct = 0
    with torch.no_grad():
        for _ in range(math.ceil(n_seq / bs)):
            tok, lab = make_batch(task, bs, length, rng)
            pred = model(tok, stack_mode=stack_mode)[:, 1:].argmax(-1)
            correct += (pred == lab).sum().item()
            total += lab.numel()
            last_correct += (pred[:, -1] == lab[:, -1]).sum().item()
    model.train()
    return correct / total, last_correct / (math.ceil(n_seq / bs) * bs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--arch", required=True, choices=["base", "state", "stack"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train_len", type=int, default=32)
    ap.add_argument("--eval_lens", default="32,64,128")
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--stack_mode", default="soft")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    task = TASKS[a.task]()
    kw = {"stack_mode": a.stack_mode} if a.arch == "stack" else {}
    model = SeqModel(task.vocab, task.n_out, a.arch, d=a.d, n_layers=a.layers, **kw)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        tok, lab = make_batch(task, a.batch, a.train_len, rng)
        logits = model(tok)[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, task.n_out), lab.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 250 == 0 or step == 1:
            acc, _ = evaluate(model, task, a.train_len, 256, np.random.default_rng(10_000 + step))
            log.append({"step": step, "loss": loss.item(), "acc": acc, "time": time.time() - t0})
            print(f"{a.task:6s} {a.arch:5s} s{a.seed} step {step:5d} loss {loss.item():.4f} "
                  f"acc@{a.train_len} {acc:.3f} ({time.time() - t0:.0f}s)", flush=True)

    eval_rng = np.random.default_rng(12345)
    res = {}
    modes = [None] + (["hard"] if a.arch == "stack" else [])
    for mode in modes:
        key = "eval" if mode is None else f"eval_{mode}"
        res[key] = {}
        for L in [int(v) for v in a.eval_lens.split(",")]:
            tok_acc, last_acc = evaluate(model, task, L, a.n_eval, eval_rng, stack_mode=mode)
            res[key][L] = {"token_acc": tok_acc, "last_acc": last_acc}
            print(f"  [{key}] len {L}: token acc {tok_acc:.3f}  last-position acc {last_acc:.3f}")

    out = {"args": vars(a), "n_params": n_params, "train_log": log, **res,
           "train_time_s": time.time() - t0}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.task}_{a.arch}_s{a.seed}.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
