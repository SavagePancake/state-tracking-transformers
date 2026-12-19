"""State-tracking tasks.  Every sequence starts with a BOS token and the model must
label every position (sequence-to-sequence), so the label at position t depends on the
whole prefix x_1..x_t.

  parity : bits in, running parity out                       (regular language, 2-state DFA)
  s3     : permutations of 3 objects in, running product out (word problem of S3, 6 states,
           the smallest non-commutative group: order matters, unlike parity)
  s5     : same for S5 (120 states, non-solvable).  Too hard for every model at the
           small scale used here (all stayed at chance in a 3000-step pilot), so not plotted.
  dyck   : brackets ( [ { ) ] } in, type of the innermost unclosed bracket out, or 'empty'
           (Dyck-3, context-free: needs a stack, not just a finite state)
"""
import itertools
import numpy as np
import torch


class Task:
    name: str
    vocab: int
    n_out: int
    bos: int

    def sample(self, batch, length, rng):
        raise NotImplementedError


class Parity(Task):
    name, vocab, n_out, bos = "parity", 3, 2, 2

    def sample(self, batch, length, rng):
        x = rng.integers(0, 2, size=(batch, length))
        y = np.cumsum(x, 1) % 2
        return x, y


class Sym(Task):
    """Word problem of the symmetric group S_n."""

    def __init__(self, n=5):
        perms = list(itertools.permutations(range(n)))
        self.name, self.n_out = f"s{n}", len(perms)
        idx = {p: i for i, p in enumerate(perms)}
        # table[a, b] = index of (perm_a o perm_b): apply b first, then a
        self.table = np.array([[idx[tuple(pa[pb[i]] for i in range(n))] for pb in perms]
                               for pa in perms])
        self.identity = idx[tuple(range(n))]
        self.vocab, self.bos = len(perms) + 1, len(perms)

    def sample(self, batch, length, rng):
        x = rng.integers(0, self.n_out, size=(batch, length))
        y = np.empty_like(x)
        state = np.full(batch, self.identity)
        for t in range(length):
            state = self.table[x[:, t], state]
            y[:, t] = state
        return x, y


class Dyck(Task):
    """Random walk over Dyck-3 prefixes.  Open with probability p_open (always open when
    the stack is empty).  Tokens 0-2 open, 3-5 close, 6 BOS; label 0-2 = type of the top
    of the stack, 3 = empty."""
    name, vocab, n_out, bos = "dyck", 7, 4, 6

    def __init__(self, k=3, p_open=0.5):
        self.k, self.p_open = k, p_open

    def sample(self, batch, length, rng):
        x = np.empty((batch, length), dtype=np.int64)
        y = np.empty((batch, length), dtype=np.int64)
        stack = np.zeros((batch, length + 1), dtype=np.int64)
        depth = np.zeros(batch, dtype=np.int64)
        rows = np.arange(batch)
        for t in range(length):
            opening = (rng.random(batch) < self.p_open) | (depth == 0)
            kind = rng.integers(0, self.k, size=batch)
            top = stack[rows, np.maximum(depth - 1, 0)]
            x[:, t] = np.where(opening, kind, self.k + top)
            stack[rows[opening], depth[opening]] = kind[opening]
            depth = np.where(opening, depth + 1, depth - 1)
            new_top = stack[rows, np.maximum(depth - 1, 0)]
            y[:, t] = np.where(depth > 0, new_top, self.k)
        return x, y


IGNORE = -100   # label of positions that are not scored (cross_entropy's default ignore_index)


class Notebook(Task):
    """The notebook game: state tracking and recall in one task.

    Three notebooks (0, 1, 2) each map keys 0..m-1 to values 0..V-1, drawn fresh and
    uniformly for every sequence.  The stack starts as (0, 1, 2), top first.

      setup  : the 3m entries "notebook j, key k -> value v", one token each, in random order
               token id = j*m*V + k*V + v                          (labels IGNORE)
      stream : L tokens, each a shuffle sigma (one of the 6 permutations of 3 stack
               positions, uniform, as in the S3 task) plus a key to look up
               token id = 3mV + sigma*m + key
               the stack is rearranged: order_t[i] = order_{t-1}[sigma_t[i]],
               so knowing the top needs the whole arrangement (all 6 states of S3)
               label = value of the key in the notebook now on top

    `length` is the stream length L; the sequence the model reads is BOS + 3m + L tokens."""

    def __init__(self, m=16, V=8):
        self.m, self.V = m, V
        self.name = f"notebook_m{m}"
        self.perms = list(itertools.permutations(range(3)))
        idx = {p: i for i, p in enumerate(self.perms)}
        # compose[a, b] = index of (perm_a o perm_b): apply b first, then a
        self.compose = np.array([[idx[tuple(pa[pb[i]] for i in range(3))] for pb in self.perms]
                                 for pa in self.perms])
        self.top_of = np.array([p[0] for p in self.perms])     # notebook on top of each arrangement
        self.identity = idx[(0, 1, 2)]
        self.n_entry = 3 * m * V
        self.vocab = self.n_entry + 6 * m + 1
        self.bos = self.vocab - 1
        self.n_out = V

    def sample_full(self, batch, length, rng):
        m, V = self.m, self.V
        vals = rng.integers(0, V, size=(batch, 3, m))                       # the notebooks
        j, k = np.meshgrid(np.arange(3), np.arange(m), indexing="ij")
        entries = (j * m * V + k * V)[None] + vals                          # (batch, 3, m)
        entries = entries.reshape(batch, 3 * m)
        order = np.argsort(rng.random((batch, 3 * m)), 1)                   # shuffle the setup
        setup = np.take_along_axis(entries, order, 1)
        sig = rng.integers(0, 6, size=(batch, length))
        key = rng.integers(0, m, size=(batch, length))
        stream = self.n_entry + sig * m + key
        arr = np.full(batch, self.identity)
        top = np.empty((batch, length), dtype=np.int64)
        for t in range(length):
            arr = self.compose[arr, sig[:, t]]                              # order_{t-1} o sigma_t
            top[:, t] = self.top_of[arr]
        rows = np.arange(batch)[:, None]
        y_stream = vals[rows, top, key]
        cand = np.stack([vals[rows, nb, key] for nb in range(3)], -1)       # (batch, L, 3)
        x = np.concatenate([setup, stream], 1)
        y = np.concatenate([np.full((batch, 3 * m), IGNORE), y_stream], 1)
        return x, y, {"top": top, "cand": cand, "key": key, "sig": sig, "vals": vals}

    def sample(self, batch, length, rng):
        x, y, _ = self.sample_full(batch, length, rng)
        return x, y

    def fields(self):
        """For each token id, the index of each of its parts, or -1 where the token has no
        such part: columns kind (0 entry, 1 shuffle, 2 BOS), notebook, shuffle, key, value.
        Used by FieldEmbedding, which embeds a token as the sum of its parts."""
        m, V = self.m, self.V
        f = np.full((self.vocab, 5), -1, dtype=np.int64)
        for t in range(self.n_entry):
            j, r = divmod(t, m * V); k, v = divmod(r, V)
            f[t] = (0, j, -1, k, v)
        for t in range(self.n_entry, self.n_entry + 6 * m):
            s, k = divmod(t - self.n_entry, m)
            f[t] = (1, -1, s, k, -1)
        f[self.bos] = (2, -1, -1, -1, -1)
        return f


class Arith(Task):
    """Nested modular arithmetic: an infix expression over digits 0..p-1 with + - * (mod p),
    * binding tighter than + and -, and round brackets nested to any depth, e.g.
    "3 * ( 4 + ( 2 - 1 ) * 3 ) + 2" (mod 5).

      tokens : digits 0..p-1, then + - * ( ), then BOS
      labels : at every token that ends an operand (a digit or a closing bracket), the value
               of the innermost still-open bracket's expression so far, as if it were closed
               there (top level when no bracket is open); other tokens are IGNORE.
               So the last label is the value of the whole expression.

    Getting a label right needs a stack: each open bracket keeps its own pending sum, term
    and operator, restored when the bracket closes (like Dyck-3, but with values to carry).
    Expressions are random but always well formed and exactly `length` tokens long, so the
    length must be odd.  A new operand is a bracket with probability p_open (if the length
    left allows it) and a closing bracket follows an operand with probability p_close."""

    def __init__(self, p=5, p_open=0.3, p_close=0.4, ops="+-*"):
        self.p, self.p_open, self.p_close = p, p_open, p_close
        self.name = f"arith_p{p}" if ops == "+-*" else f"arith_pm_p{p}"   # pm: + and - only
        self.PLUS, self.MINUS, self.TIMES, self.OPEN, self.CLOSE = range(p, p + 5)
        self.vocab, self.bos, self.n_out = p + 6, p + 5, p
        self.ops = [{"+": self.PLUS, "-": self.MINUS, "*": self.TIMES}[c] for c in ops]

    @staticmethod
    def _feasible(need_operand, depth, left):
        # every expression has an odd number of tokens; finishing needs `depth` closings
        need = depth + (1 if need_operand else 0)
        return left >= need and (left - need) % 2 == 0

    def sample_full(self, batch, length, rng):
        if length % 2 == 0:
            raise ValueError("arith expressions have an odd number of tokens")
        p = self.p
        x = np.empty((batch, length), np.int64)
        y = np.full((batch, length), IGNORE, np.int64)
        depth_at = np.zeros((batch, length), np.int64)
        for b in range(batch):
            stack = [[0, None, 1, False]]           # per bracket: sum, term, sign, pending *
            need, depth = True, 0
            for t in range(length):
                left = length - t - 1
                if need:
                    if depth + 1 <= 64 and self._feasible(True, depth + 1, left) and \
                            rng.random() < self.p_open:
                        tok = self.OPEN
                    else:
                        tok = int(rng.integers(p))
                else:
                    can_close = depth > 0 and self._feasible(False, depth - 1, left)
                    can_op = self._feasible(True, depth, left - 0)
                    if can_close and (not can_op or rng.random() < self.p_close):
                        tok = self.CLOSE
                    else:
                        tok = int(rng.choice(self.ops))
                x[b, t] = tok
                top = stack[-1]
                if tok == self.OPEN:
                    stack.append([0, None, 1, False]); depth += 1
                    need = True
                elif tok in (self.PLUS, self.MINUS):
                    top[0] = (top[0] + top[2] * top[1]) % p
                    top[1], top[2], top[3] = None, (1 if tok == self.PLUS else -1), False
                    need = True
                elif tok == self.TIMES:
                    top[3] = True; need = True
                else:                                    # a digit or a closing bracket
                    if tok == self.CLOSE:
                        inner = stack.pop(); depth -= 1
                        v = (inner[0] + inner[2] * inner[1]) % p
                        top = stack[-1]
                    else:
                        v = tok
                    top[1] = (top[1] * v) % p if top[3] else v
                    top[3] = False
                    y[b, t] = (top[0] + top[2] * top[1]) % p
                    need = False
                depth_at[b, t] = depth
            assert depth == 0 and not need
        return x, y, {"depth": depth_at}

    def sample(self, batch, length, rng):
        x, y, _ = self.sample_full(batch, length, rng)
        return x, y


TASKS = {"parity": Parity, "s3": lambda: Sym(3), "s5": lambda: Sym(5), "dyck": Dyck,
         "notebook": Notebook, "arith": Arith,
         "arith_pm": lambda: Arith(ops="+-")}


def make_task(name, **kw):
    return Notebook(**kw) if name == "notebook" else TASKS[name]()


def make_batch(task, batch, length, rng, device="cpu", full=False):
    if full:
        x, y, info = task.sample_full(batch, length, rng)
    else:
        x, y = task.sample(batch, length, rng)
    bos = np.full((batch, 1), task.bos)
    tokens = torch.as_tensor(np.concatenate([bos, x], 1), dtype=torch.long, device=device)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    if full:
        return tokens, labels, info
    return tokens, labels   # predictions are read at positions 1..len(x)
