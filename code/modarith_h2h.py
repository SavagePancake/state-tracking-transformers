"""Head-to-head with Deletang et al. (ICLR 2023), Modular Arithmetic (DCF), at the size of
the paper's RNN (70,405 parameters).

Same data and scoring as the paper: expressions from their generator (digits 0-4, + - *,
brackets, mod 5), training lengths U(1, 40), batch 128; test lengths 41..500, 512 per
length, from a fixed test set (seed 2023); score = per-sequence accuracy averaged over the
test lengths.  Input is [BOS] expression [EMPTY] and the answer is read at the EMPTY
token, as their models read it after one empty token.

--kind state   State-Tracking Transformer (STT), the model of the first head-to-head
--kind stack   Hierarchical STT (HSTT): STT plus the pointer stack (push / pop / no-op)

The HSTT trains with the soft stack.  At test time it is scored twice: with the soft
stack (as trained) and with the hard, discrete stack (arg-max actions).

python modarith_h2h.py --make_testset testset.npz              # same draws as their code
python modarith_h2h.py --kind stack --seed 0 --steps 100000 --testset testset.npz --out res/
python modarith_h2h.py --kind stack --time_only 200             # ms per training step
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

from models import SeqModel, set_scan

MOD = 5
CH = {str(i): i for i in range(MOD)}
CH.update({"+": MOD, "-": MOD + 1, "*": MOD + 2, "(": MOD + 3, ")": MOD + 4})
EMPTY, BOS, VOCAB = MOD + 6, MOD + 7, MOD + 8     # their ids 0..10 ('x', '=' unused), then ours
TARGET = 70405                                     # the paper's RNN, counted with their code
TEST_LENS = list(range(41, 501))


def gen(length, mult=True):
    """Port of their generate_one_expression_and_result (same draws from np.random)."""
    def term():
        t = np.random.randint(low=0, high=MOD)
        return str(t), t
    if length < 1:
        raise ValueError(length)
    if length == 1:
        return term()
    if length == 2:
        s, v = term(); return f"-{s}", -v % MOD
    if length == 3:
        s, v = term(); return f"({s})", v % MOD
    if length == 4:
        s, v = term(); return f"(-{s})", -v % MOD
    ll = np.random.randint(low=1, high=length - 3)
    rl = length - (ll + 3)
    ls, lv = gen(ll, mult)
    rs, rv = gen(rl, mult)
    op = np.random.randint(low=0, high=3 if mult else 2)
    if op == 0:
        return "(" + ls + "+" + rs + ")", (lv + rv) % MOD
    if op == 1:
        return "(" + ls + "-" + rs + ")", (lv - rv) % MOD
    return "(" + ls + "*" + rs + ")", (lv * rv) % MOD


def make_testset(path, seed=2023, n=512):
    """Their generate_raw_dataset(n * len(lens), lens, 5, mult=True) after np.random.seed(seed):
    lengths in order, n expressions each, so the draws (and the test set) are the same."""
    np.random.seed(seed)
    arrs = {}
    for L in TEST_LENS:
        pairs = [gen(L) for _ in range(n)]
        arrs[f"x{L}"] = np.array([[CH[c] for c in s] for s, _ in pairs], dtype=np.int8)
        arrs[f"y{L}"] = np.array([v for _, v in pairs], dtype=np.int8)
    np.savez_compressed(path, **arrs)


def to_tokens(x):
    n = x.shape[0]
    return torch.as_tensor(np.concatenate([np.full((n, 1), BOS), x, np.full((n, 1), EMPTY)], 1),
                           dtype=torch.long)


def train_batch(n, length):
    pairs = [gen(length) for _ in range(n)]
    x = np.array([[CH[c] for c in s] for s, _ in pairs])
    return to_tokens(x), torch.as_tensor([v for _, v in pairs])


def count(kind, **kw):
    return sum(p.numel() for p in SeqModel(VOCAB, MOD, kind, **kw).parameters())


def match(kind, target=TARGET):
    """Width d (multiple of 4, 4 heads), then feed-forward width d_ff, to land within 1%."""
    d = min(range(32, 129, 4), key=lambda d: abs(count(kind, d=d) - target))
    kw = {"d": d}
    n = count(kind, **kw)
    if abs(n - target) > .01 * target:
        kw["d_ff"] = max(d, min(8 * d, round(4 * d + (target - n) / (2 * (2 * d + 1)))))
    n = count(kind, **kw)
    assert abs(n - target) <= .01 * target, (kw, n, target)
    return kw, n


def evaluate(model, test, lens, mode=None, bs=128):
    model.eval()
    acc = {}
    with torch.no_grad():
        for L in lens:
            x, y = test[f"x{L}"].astype(np.int64), test[f"y{L}"].astype(np.int64)
            hit = 0
            for i in range(0, len(x), bs):
                pred = model(to_tokens(x[i:i + bs]), mode)[:, -1].argmax(-1).numpy()
                hit += int((pred == y[i:i + bs]).sum())
            acc[L] = hit / len(x)
    model.train()
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="stack", choices=["state", "stack"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_train_len", type=int, default=40)
    ap.add_argument("--testset", default="testset.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--log_every", type=int, default=1000)
    ap.add_argument("--eval_modes", default="soft,hard", help="HSTT stack modes to score")
    ap.add_argument("--eval_lens", default="", help="e.g. 41-60,100-200 (default all)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--time_only", type=int, default=0, help="time this many steps and exit")
    ap.add_argument("--make_testset", default="", help="write the fixed test set here and exit")
    a = ap.parse_args()
    if a.make_testset:
        make_testset(a.make_testset)
        print("saved", a.make_testset)
        return
    torch.set_num_threads(a.threads)
    set_scan("factored")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    kw, n_params = match(a.kind)
    model = SeqModel(VOCAB, MOD, a.kind, **kw)
    name = {"state": "stt", "stack": "hstt"}[a.kind]
    print(f"{name.upper()} {kw} params {n_params} (paper RNN {TARGET})", flush=True)
    steps = a.time_only or a.steps
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    log, t0, run_loss, run_acc = [], time.time(), 0.0, 0.0
    for step in range(1, steps + 1):
        length = np.random.randint(1, a.max_train_len + 1)
        tok, lab = train_batch(a.batch, length)
        logits = model(tok)[:, -1]
        loss = F.cross_entropy(logits, lab)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run_loss += loss.item(); run_acc += (logits.argmax(-1) == lab).float().mean().item()
        if step % a.log_every == 0:
            log.append({"step": step, "loss": run_loss / a.log_every, "train_acc": run_acc / a.log_every,
                        "time": time.time() - t0})
            print(f"step {step} loss {log[-1]['loss']:.4f} train acc {log[-1]['train_acc']:.3f} "
                  f"({log[-1]['time']:.0f}s)", flush=True)
            run_loss = run_acc = 0.0
    train_time = time.time() - t0
    if a.time_only:
        print(f"TIMING {1000 * train_time / steps:.1f} ms/step", flush=True)
        return
    os.makedirs(a.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.out, f"{name}_s{a.seed}.pt"))
    test = np.load(a.testset)
    lens = sorted(int(k[1:]) for k in test.files if k.startswith("x"))
    if a.eval_lens:
        keep = set()
        for part in a.eval_lens.split(","):
            lo, hi = map(int, part.split("-"))
            keep |= set(range(lo, hi + 1))
        lens = [L for L in lens if L in keep]
    res = {"args": vars(a), "model": a.kind, "kw": kw, "n_params": n_params,
           "train_log": log, "train_time_s": train_time, "eval": {}}
    modes = a.eval_modes.split(",") if a.kind == "stack" else ["none"]
    for mode in modes:
        t1 = time.time()
        acc = evaluate(model, test, lens, None if mode == "none" else mode)
        score = float(np.mean([acc[L] for L in lens]))
        res["eval"][mode] = {"score": score, "acc_by_len": acc, "eval_time_s": time.time() - t1}
        print(json.dumps({"seed": a.seed, "mode": mode, "score": score}), flush=True)
        with open(os.path.join(a.out, f"{name}_s{a.seed}.json"), "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
