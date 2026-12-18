"""Data generators for every task in the paper.

Every task makes integer arrays (x, y) of shape (batch, length): one label per input
token, where the label at position t depends on the whole prefix x_1..x_t. Positions
that are not scored (for example the notebook setup) have the label IGNORE.
train.py puts a start (BOS) token in front of x before it reaches a model.

  Parity            bits in, running parity out                      (2-state automaton)
  S3                permutations of 3 objects in, running product out (6 states, order matters)
  Dyck-3            brackets ( [ { ) ] } in, type of the innermost open bracket out
  Notebook          key-value notebooks, then a stream of (shuffle, key) tokens;
                    answer = the key's value in the notebook now on top
                    (3 notebooks: shuffles are all of S3; 5 or 8: ScalableNotebook)
  Nested Notebook   PUSH a notebook / POP back to the previous one / READ a key
  Nested Return     the same PUSH / POP structure with no lookup: READ returns the
                    symbol on top of the stack
  DepthDyck         Dyck-3 at an exact nesting depth (used only for depth stress tests)
"""
import itertools

import numpy as np

IGNORE = -100   # label of positions that are not scored (cross_entropy's ignore_index)


class Task:
    name: str
    vocab: int
    n_out: int
    bos: int

    def sample(self, batch, length, rng):
        raise NotImplementedError


# ---------------------------------------------------------------- classic tasks
class Parity(Task):
    name, vocab, n_out, bos = "parity", 3, 2, 2

    def sample(self, batch, length, rng):
        x = rng.integers(0, 2, size=(batch, length))
        y = np.cumsum(x, 1) % 2
        return x, y


class Sym(Task):
    """Word problem of the symmetric group S_n (the paper uses n = 3)."""

    def __init__(self, n=3):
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
    """Random walk over Dyck-3 prefixes. Open with probability p_open (always open when
    the stack is empty). Tokens 0-2 open, 3-5 close, 6 BOS; label 0-2 = type of the top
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


# --------------------------------------------------------------- notebook game
class Notebook(Task):
    """The Notebook task with three notebooks: state tracking and lookup in one task.

    Three notebooks (0, 1, 2) each map keys 0..m-1 to values 0..V-1, drawn fresh and
    uniformly for every sequence. The stack starts as (0, 1, 2), top first.

      setup  : the 3m entries "notebook j, key k -> value v", one token each, in random order
               token id = j*m*V + k*V + v                          (labels IGNORE)
      stream : L tokens, each a shuffle sigma (one of the 6 permutations of 3 stack
               positions, uniform, as in the S3 task) plus a key to look up
               token id = 3mV + sigma*m + key
               the stack is rearranged: order_t[i] = order_{t-1}[sigma_t[i]]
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


class ScalableNotebook(Task):
    """The Notebook task with n > 3 notebooks ("Notebook, 5 notebooks" in Table 1).
    Each shuffle is the identity (prob. 1/6), a random swap of two notebooks (1/2), or a
    left or right rotation (1/6 each). At n = 3 this would be uniform over S3."""

    def __init__(self, n=5, m=16, V=8):
        self.n, self.m, self.V = n, m, V
        self.name = f"notebook_n{n}_m{m}"
        ops = [list(range(n))]
        for a, b in itertools.combinations(range(n), 2):
            p = list(range(n))
            p[a], p[b] = p[b], p[a]
            ops.append(p)
        ops.extend([list(range(1, n)) + [0], [n-1] + list(range(n-1))])
        self.ops = np.asarray(ops)
        self.probs = np.array([1/6] + [.5/(len(ops)-3)]*(len(ops)-3) + [1/6, 1/6])
        self.n_entry = n*m*V
        self.bos = self.n_entry + len(ops)*m
        self.vocab, self.n_out = self.bos+1, V

    def fields(self):
        f = np.full((self.vocab, 5), -1, np.int64)
        for t in range(self.n_entry):
            nb, rem = divmod(t, self.m*self.V)
            key, val = divmod(rem, self.V)
            f[t] = (0, nb, -1, key, val)
        for t in range(self.n_entry, self.bos):
            sig, key = divmod(t-self.n_entry, self.m)
            f[t] = (1, -1, sig, key, -1)
        f[self.bos, 0] = 2
        return f

    def sample_full(self, batch, length, rng):
        vals = rng.integers(self.V, size=(batch, self.n, self.m))
        setup = (np.arange(self.n*self.m).reshape(1, self.n, self.m)*self.V + vals).reshape(batch,-1)
        setup = np.take_along_axis(setup, np.argsort(rng.random(setup.shape), axis=1), axis=1)
        sig = rng.choice(len(self.ops), size=(batch,length), p=self.probs)
        key = rng.integers(self.m, size=(batch,length))
        stream = self.n_entry + sig*self.m + key
        order = np.broadcast_to(np.arange(self.n), (batch,self.n)).copy()
        top = np.empty_like(key)
        for t in range(length):
            order = np.take_along_axis(order, self.ops[sig[:,t]], axis=1)
            top[:,t] = order[:,0]
        cand = vals[np.arange(batch)[:,None,None], np.arange(self.n)[None,None,:], key[:,:,None]]
        y = np.take_along_axis(cand, top[:,:,None], axis=2)[:,:,0]
        return (np.concatenate([setup,stream],1), np.concatenate([np.full(setup.shape,IGNORE),y],1),
                {"top":top,"cand":cand,"key":key,"sig":sig,"vals":vals})

    def sample(self, batch, length, rng):
        x,y,_ = self.sample_full(batch,length,rng)
        return x,y


# ----------------------------------------------------------------- nested tasks
def balanced_path(pairs, peak, rng):
    """Random balanced +1/-1 walk (push/pop) with EXACT maximum depth `peak`.
    Feasibility constraints prevent the generator from getting stuck.
    Not claimed to be uniform over all walks."""
    if not 1 <= peak <= pairs:
        raise ValueError("peak must lie between 1 and pairs")
    ups = downs = depth = 0
    hit = False
    path = []
    while downs < pairs:
        can_up = ups < pairs and depth < peak
        can_down = depth > 0 and (hit or pairs - ups >= peak - (depth - 1))
        if can_up and (not can_down or rng.random() < .5):
            depth += 1
            ups += 1
            hit |= depth == peak
            path.append(1)
        elif can_down:
            depth -= 1
            downs += 1
            path.append(-1)
        else:
            raise AssertionError("infeasible path")
    return path


class NestedTask(Task):
    """Nested Notebook (notebook=True) and Nested Return (notebook=False).

    Tokens: PUSH <symbol>, POP, READ <key>, NO-OP. A balanced random path reaches a
    sampled peak depth between 1 and `depth` (8 in training); every POP is followed by a
    READ, and extra READ / NO-OP tokens are interleaved. Only READ positions are scored.
      Nested Notebook: PUSH makes one of n notebooks active (notebook 0 at the start) and
                       READ asks for a key's value in the active notebook. The notebooks'
                       entries come first, as in the Notebook task.
      Nested Return:   PUSH one of 3 symbols; READ answers the symbol on top (or EMPTY).
    With exact_depth=True every sequence reaches exactly `depth` (depth stress tests)."""

    def __init__(self, notebook=False, n=3, m=16, V=8, depth=8, exact_depth=False):
        self.notebook, self.n, self.m, self.V = notebook, n, m, V
        self.depth, self.exact_depth = depth, exact_depth
        self.name = f"nested_notebook_n{n}_m{m}" if notebook else "nested_return"
        self.n_entry = n*m*V if notebook else 0
        self.n_symbols = n if notebook else 3
        self.push0 = self.n_entry
        self.pop = self.push0 + self.n_symbols
        self.read0 = self.pop + 1
        self.n_keys = m if notebook else 1
        self.noop = self.read0+self.n_keys
        self.bos = self.noop+1
        self.vocab, self.n_out = self.bos+1, V if notebook else 4

    def fields(self):
        if not self.notebook:
            return None
        f = np.full((self.vocab, 4), -1, np.int64)  # kind, notebook, key, value
        for t in range(self.n_entry):
            nb, rem = divmod(t,self.m*self.V)
            key,val = divmod(rem,self.V)
            f[t] = (0,nb,key,val)
        for nb in range(self.n):
            f[self.push0+nb] = (1,nb,-1,-1)
        f[self.pop,0] = 2
        for key in range(self.m):
            f[self.read0+key] = (3,-1,key,-1)
        f[self.noop,0], f[self.bos,0] = 4,5
        return f

    def sample_full(self,batch,length,rng):
        # 3 tokens per pair (push, pop, mandatory read); extra tokens
        # are inserted as reads/noops, never between a pop and its read.
        maxdepth = min(self.depth, length//3)
        if maxdepth < 1 or (self.exact_depth and maxdepth != self.depth):
            raise ValueError("length must be at least 3*depth for exact nested depth")
        stream = np.empty((batch,length),np.int64)
        y = np.full_like(stream,IGNORE)
        depth = np.zeros_like(stream)
        top = np.zeros_like(stream)
        actions = np.full_like(stream,2)
        after_pop = np.zeros_like(stream,dtype=bool)
        keys = np.zeros_like(stream)
        vals = rng.integers(self.V,size=(batch,self.n,self.m)) if self.notebook else None
        for b in range(batch):
            peak = maxdepth if self.exact_depth else int(rng.integers(1,maxdepth+1))
            # Leave room for random extra observations whenever possible.
            pairs = int(rng.integers(peak,length//3+1))
            path = balanced_path(pairs,peak,rng)
            blocks = [[int(rng.integers(self.n_symbols))+self.push0] if op==1
                      else [self.pop, self.read0+int(rng.integers(self.n_keys))] for op in path]
            extras = rng.integers(len(blocks)+1,size=length-3*pairs)
            seq = []
            for i in range(len(blocks)+1):
                for _ in range(np.count_nonzero(extras==i)):
                    seq.append(self.noop if rng.random()<.35 else self.read0+int(rng.integers(self.n_keys)))
                if i < len(blocks): seq.extend(blocks[i])
            stack = [0 if self.notebook else 3]
            for t,token in enumerate(seq):
                stream[b,t] = token
                if self.push0 <= token < self.pop:
                    stack.append(token-self.push0); actions[b,t]=0
                elif token == self.pop:
                    stack.pop(); actions[b,t]=1
                elif self.read0 <= token < self.noop:
                    key = token-self.read0
                    keys[b,t]=key
                    y[b,t] = vals[b,stack[-1],key] if self.notebook else stack[-1]
                    after_pop[b,t] = t>0 and seq[t-1]==self.pop
                depth[b,t], top[b,t] = len(stack)-1,stack[-1]
        info = {"depth":depth,"top":top,"actions":actions,"after_pop":after_pop,"key":keys}
        if self.notebook:
            setup = (np.arange(self.n*self.m).reshape(1,self.n,self.m)*self.V+vals).reshape(batch,-1)
            setup = np.take_along_axis(setup,np.argsort(rng.random(setup.shape),axis=1),axis=1)
            info["cand"] = vals[np.arange(batch)[:,None,None], np.arange(self.n)[None,None,:], keys[:,:,None]]
            info["vals"] = vals
            return np.concatenate([setup,stream],1),np.concatenate([np.full(setup.shape,IGNORE),y],1),info
        return stream,y,info

    def sample(self,batch,length,rng):
        x,y,_=self.sample_full(batch,length,rng)
        return x,y


class DepthDyck(Task):
    """Exact-depth balanced Dyck-3, used only for the depth stress test of Dyck runs
    (training always uses the random-walk Dyck above)."""
    name, vocab, n_out, bos = "dyck", 7, 4, 6

    def __init__(self, depth): self.depth = depth

    def sample_full(self,batch,length,rng):
        if length%2 or self.depth>length//2:
            raise ValueError("even length and depth <= length/2 required")
        x,y,depth,actions = [np.empty((batch,length),np.int64) for _ in range(4)]
        for b in range(batch):
            stack=[]
            for t,op in enumerate(balanced_path(length//2,self.depth,rng)):
                if op==1:
                    k=int(rng.integers(3)); stack.append(k); x[b,t]=k; actions[b,t]=0
                else:
                    x[b,t]=stack.pop()+3; actions[b,t]=1
                y[b,t]=stack[-1] if stack else 3
                depth[b,t]=len(stack)
        return x,y,{"depth":depth,"actions":actions}

    def sample(self,batch,length,rng):
        x,y,_=self.sample_full(batch,length,rng)
        return x,y


# ------------------------------------------------------------------ factory
def make_task(task, n=3, m=16, V=8, depth=8, exact_depth=False):
    """task: parity | s3 | dyck | notebook | nested_notebook | nested_return.
    n = number of notebooks, m = keys per notebook, V = values, depth = maximum
    nesting depth of the nested tasks."""
    if task == "parity":
        return Parity()
    if task == "s3":
        return Sym(3)
    if task == "dyck":
        return DepthDyck(depth) if exact_depth else Dyck()
    if task == "notebook":
        return Notebook(m, V) if n == 3 else ScalableNotebook(n, m, V)
    if task in ("nested_return", "nested_notebook"):
        return NestedTask(task == "nested_notebook", n, m, V, depth, exact_depth)
    raise ValueError(f"unknown task {task!r}")
