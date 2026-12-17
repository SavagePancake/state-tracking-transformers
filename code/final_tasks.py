"""Final report tasks. Original tasks/Notebook are unchanged for backwards compatibility."""
import itertools
import numpy as np
from tasks import Task, Notebook, IGNORE, make_task as original_task


def balanced_path(pairs, peak, rng):
    """Random balanced +/-1 walk having EXACT maximum depth peak.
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


class ScalableNotebook(Task):
    """Generalizes uniform S3 shuffle to identity (1/6), random swap (1/2),
    and left/right rotations (1/6 each). At n=3 this is uniform over S3.
    The original 3-notebook benchmark keeps its original token IDs."""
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
        return np.concatenate([setup,stream],1), np.concatenate([np.full(setup.shape,IGNORE),y],1), {"top":top,"cand":cand,"key":key,"sig":sig,"vals":vals}

    def sample(self, batch, length, rng):
        x,y,_ = self.sample_full(batch,length,rng)
        return x,y


class NestedTask(Task):
    """Balanced anonymous push/pop with READ labels only.
    Each pop is immediately followed by READ; random extra reads/no-ops
    are interleaved. Each sequence reaches a sampled (or prescribed) depth.
    Root is EMPTY for Return, notebook 0 for Nested Notebook."""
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
    """Exact-depth balanced Dyck-3 stress test, separate from original random-walk training."""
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


def make_task(task, n=3, m=16, V=8, depth=8, exact_depth=False):
    if task=="notebook":
        return Notebook(m,V) if n==3 else ScalableNotebook(n,m,V)
    if task in ("nested_return","nested_notebook"):
        return NestedTask(task=="nested_notebook",n,m,V,depth,exact_depth)
    if task=="dyck" and exact_depth:
        return DepthDyck(depth)
    return original_task(task)


class NotebookControl(Notebook):
    """Original notebook distribution, but identity or adjacent inverse
    shuffle pairs. Keys remain random. The exact top is recomputed."""
    def __init__(self,m,V,control):
        super().__init__(m,V)
        if control not in ("identity","inverse_pairs"):raise ValueError(control)
        self.control=control
    def sample_full(self,batch,length,rng):
        x,y,info=super().sample_full(batch,length,rng)
        sig=np.full((batch,length),self.identity,dtype=np.int64)
        if self.control=="inverse_pairs":
            inv=np.array([np.flatnonzero(self.compose[i]==self.identity)[0] for i in range(6)])
            sig[:,::2]=rng.integers(6,size=(batch,(length+1)//2))
            sig[:,1::2]=inv[sig[:,:length-1:2]]
        x[:,-length:]=self.n_entry+sig*self.m+info["key"]
        arr=np.full(batch,self.identity)
        for t in range(length):
            arr=self.compose[arr,sig[:,t]]
            info["top"][:,t]=self.top_of[arr]
        y[:,-length:]=np.take_along_axis(info["cand"],info["top"][:,:,None],axis=-1)[:,:,0]
        info["sig"]=sig
        return x,y,info
