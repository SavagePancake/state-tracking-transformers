"""Train one (task, architecture, seed) and write a JSON result.  Extends train.py to the
notebook game and the RNN and DeltaNet baselines; on parity, s3 and dyck it uses the same
settings as train.py.  From the top folder of the repository:

python code/exp.py --task notebook --m 16 --embed fields --arch state --seed 0 --out results/notebook_game
python code/exp.py --task parity --arch lstm --seed 0 --out results/rnn_baselines

arch: base (Transformer) | state (State-Tracking Transformer) | rnn (recurrence, no
attention) | deltanet (DeltaNet, beta up to 2) | deltaproduct (DeltaProduct, 2 steps
per token) | lstm.  Only positions with a label other
than IGNORE are trained and scored.
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # works under python -P / -I too
import numpy as np
import torch
import torch.nn.functional as F

from models import build_model, set_scan, INIT
from tasks import IGNORE, make_task, make_batch


def evaluate(model, task, length, n_seq, seed, bs=128, notebook=False):
    """Accuracy over scored positions, accuracy at each stream position, and for the
    notebook game the split of errors into tracking and lookup errors."""
    rng = np.random.default_rng(seed)
    model.eval()
    correct = total = last_correct = n_last = 0
    pos_correct = np.zeros(length)
    pos_total = np.zeros(length)
    split = {"distinct": 0, "distinct_correct": 0, "tracking_err": 0, "lookup_err": 0}
    arith = task.name.startswith("arith")
    depth_correct, depth_total = np.zeros(65), np.zeros(65)   # by bracket depth at the label
    with torch.no_grad():
        for _ in range(math.ceil(n_seq / bs)):
            if notebook or arith:
                tok, lab, info = make_batch(task, bs, length, rng, full=True)
            else:
                tok, lab = make_batch(task, bs, length, rng)
            pred = model(tok)[:, 1:].argmax(-1)
            mask = lab != IGNORE
            hit = (pred == lab) & mask
            correct += hit.sum().item()
            total += mask.sum().item()
            last_correct += hit[:, -1].sum().item()
            n_last += mask[:, -1].sum().item()
            p, h = pred[:, -length:].numpy(), hit[:, -length:].numpy()   # the scored stream part
            pos_correct += h.sum(0)
            pos_total += bs
            if arith:
                dep, m_ = info["depth"], mask.numpy()
                np.add.at(depth_correct, dep[m_], h[m_])
                np.add.at(depth_total, dep[m_], 1)
            if notebook:
                cand, top = info["cand"], info["top"]
                distinct = (cand[..., 0] != cand[..., 1]) & (cand[..., 0] != cand[..., 2]) & \
                           (cand[..., 1] != cand[..., 2])
                wrong_nb = np.zeros_like(distinct)
                for nb in range(3):
                    wrong_nb |= (p == cand[..., nb]) & (top != nb)
                split["distinct"] += int(distinct.sum())
                split["distinct_correct"] += int((distinct & h).sum())
                split["tracking_err"] += int((distinct & ~h & wrong_nb).sum())
                split["lookup_err"] += int((distinct & ~h & ~wrong_nb).sum())
    model.train()
    out = {"token_acc": correct / total, "last_acc": last_correct / n_last,
           "pos_acc": (pos_correct / pos_total).round(4).tolist()}
    if notebook:
        out["split"] = split
    if arith:
        n = int(np.nonzero(depth_total)[0].max()) + 1
        out["depth_acc"] = (depth_correct[:n] / np.maximum(depth_total[:n], 1)).round(4).tolist()
        out["depth_n"] = depth_total[:n].astype(int).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--arch", required=True, choices=["base", "state", "rnn", "deltanet", "deltaproduct", "lstm"])
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--V", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train_len", type=int, default=32)
    ap.add_argument("--eval_lens", default=None)
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--d_ff", type=int, default=None, help="feed-forward width (to match parameter counts)")
    ap.add_argument("--hidden", type=int, default=88, help="LSTM hidden size (to match parameter counts)")
    ap.add_argument("--ckpt", default=None, help="folder to save the trained weights in")
    ap.add_argument("--scan", default="factored", choices=["parallel", "sequential", "factored"],
                    help="how the recurrence is computed; all give the same states up to rounding")
    ap.add_argument("--beta_bias", type=float, default=None,
                    help="initial bias of the beta layer (state and rnn models); default: PyTorch's")
    ap.add_argument("--embed", default="token", choices=["token", "fields"],
                    help="notebook game only: one vector per token, or the sum of its parts' vectors")
    a = ap.parse_args()
    set_scan(a.scan)
    INIT["beta_bias"] = a.beta_bias

    notebook = a.task == "notebook"
    if a.task.startswith("arith") and a.train_len % 2 == 0:
        a.train_len -= 1                 # expressions have an odd number of tokens
    eval_lens = a.eval_lens or ("32,64,128,256" if notebook else
                                "31,63,127,255" if a.task.startswith("arith") else "32,64,128")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    task = make_task(a.task, m=a.m, V=a.V) if notebook else make_task(a.task)
    fields = task.fields() if (notebook and a.embed == "fields") else None
    model = build_model(a.arch, task.vocab, task.n_out, d=a.d, n_layers=a.layers, fields=fields,
                        d_ff=a.d_ff, hidden=a.hidden)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    tag = f"{task.name}_{a.arch}_s{a.seed}"
    if notebook and a.embed == "fields":
        task.name = f"{task.name}_fields"
        tag = f"{task.name}_{a.arch}_s{a.seed}"
    log, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        tok, lab = make_batch(task, a.batch, a.train_len, rng)
        logits = model(tok)[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, task.n_out), lab.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 250 == 0 or step == 1:
            acc = evaluate(model, task, a.train_len, 256, 10_000 + step, notebook=notebook)["token_acc"]
            log.append({"step": step, "loss": loss.item(), "acc": acc, "time": time.time() - t0})
            print(f"{tag} step {step:5d} loss {loss.item():.4f} acc@{a.train_len} {acc:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    train_time = time.time() - t0

    res = {}
    for L in [int(v) for v in eval_lens.split(",")]:
        # the same test sequences for every model and seed: the seed depends on the length only
        res[L] = evaluate(model, task, L, a.n_eval, 12345 + L, notebook=notebook)
        print(f"  {tag} len {L}: token acc {res[L]['token_acc']:.3f}", flush=True)

    out = {"args": vars(a), "task": task.name, "n_params": n_params, "train_log": log,
           "eval": res, "train_time_s": train_time, "total_time_s": time.time() - t0}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    if a.ckpt:
        try:
            os.makedirs(a.ckpt, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(a.ckpt, f"{tag}.pt"))
        except OSError as e:                     # a failed save must not lose the result
            print("checkpoint not saved:", e, flush=True)


if __name__ == "__main__":
    main()
