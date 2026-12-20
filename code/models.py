"""Three small causal sequence models for state-tracking experiments.

  * Transformer          - standard pre-LN causal transformer (baseline).
  * StateTransformer     - Architecture 1: a linear recurrent state
                           s_t = A(x_t) s_{t-1} + b(x_t) is computed in every layer and
                           concatenated to the token before the Q/K/V projections:
                           z_t = [x_t ; s_t],  q,k,v = W_{Q,K,V} z_t.
  * StackStateTransformer- Architecture 2: Architecture 1 plus a pointer stack.
                           A controller picks push / pop / no-op from [x_t ; s_t ; r_{t-1}],
                           a pointer p_t walks a linked list P[.] over earlier tokens,
                           r_t = u_{p_t} is read from the top of the stack and
                           z_t = [x_t ; s_t ; r_t].  Attention scores get a bonus
                           lambda_t * m_ti for tokens i that are currently on the stack.

No positional encodings are used in any model (NoPE): the causal mask is the only
source of order information, so all three models are compared on equal footing and
nothing about the input format changes at longer test lengths.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- utils
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class MLP(nn.Module):
    def __init__(self, d, mult=4, d_ff=None):
        super().__init__()
        h = d_ff or mult * d                       # d_ff: feed-forward width, for matching sizes
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class CausalAttention(nn.Module):
    """Softmax attention whose Q/K/V come from z (dim d_in) and whose output has dim d.
    An optional additive score bias (B, H, T, T) implements the stack-aware scores."""

    def __init__(self, d_in, d, n_heads):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.dk = n_heads, d // n_heads
        self.q = nn.Linear(d_in, d, bias=False)
        self.k = nn.Linear(d_in, d, bias=False)
        self.v = nn.Linear(d_in, d, bias=False)
        self.o = nn.Linear(d, d)

    def forward(self, z, bias=None):
        B, T, _ = z.shape
        q = self.q(z).view(B, T, self.h, self.dk).transpose(1, 2)
        k = self.k(z).view(B, T, self.h, self.dk).transpose(1, 2)
        v = self.v(z).view(B, T, self.h, self.dk).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.dk)          # e_ti = q_t.k_i / sqrt(d_k)
        if bias is not None:
            scores = scores + bias                                        # + lambda_t * m_ti
        causal = torch.ones(T, T, dtype=torch.bool, device=z.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        y = scores.softmax(-1) @ v
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


# ------------------------------------------------------------------- DeltaNet
def delta_rule_chunked(q, k, v, beta, chunk=16):
    """All outputs o_t = S_t q_t of the delta rule S_t = S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T,
    S_0 = 0, for q, k, v: (B, H, T, d) and beta: (B, H, T).

    Chunked (WY) form of Yang et al. 2024: within a chunk of C steps the C updates are
    folded into two triangular solves, so the Python loop runs over T/C chunks instead of
    T steps.  Gives the same outputs as the step-by-step loop, up to rounding."""
    B, H, T, d = q.shape
    pad = (-T) % chunk                                     # zero k, v, beta: no effect on S
    if pad:
        q, k, v = (F.pad(y, (0, 0, 0, pad)) for y in (q, k, v))
        beta = F.pad(beta, (0, pad))
    N, C = (T + pad) // chunk, chunk
    q, k, v = (y.reshape(B, H, N, C, d) for y in (q, k, v))
    beta = beta.reshape(B, H, N, C, 1)
    kb, vb = k * beta, v * beta
    # (I + strictly-lower(beta_i k_i.k_j)) W = beta k,  same for U with beta v
    M = torch.eye(C, dtype=q.dtype, device=q.device) + torch.tril(kb @ k.transpose(-1, -2), -1)
    W = torch.linalg.solve_triangular(M, kb, upper=False, unitriangular=True)
    U = torch.linalg.solve_triangular(M, vb, upper=False, unitriangular=True)
    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    S = q.new_zeros(B, H, d, d)                            # (d_k, d_v): the transpose of the text's S
    out = []
    for i in range(N):
        qi, ki = q[:, :, i], k[:, :, i]
        v_new = U[:, :, i] - W[:, :, i] @ S                # what each step actually writes
        scores = (qi @ ki.transpose(-1, -2)).masked_fill(~causal, 0)
        out.append(qi @ S + scores @ v_new)                # reads from earlier chunks + this one
        S = S + ki.transpose(-1, -2) @ v_new
    return torch.stack(out, 2).reshape(B, H, N * C, d)[:, :, :T]


class DeltaNetMixer(nn.Module):
    """DeltaNet token mixing (Yang et al. 2024), used in place of attention.

    Each head keeps a matrix memory S (d_v x d_k) and updates it with the delta rule
        S_t = S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
            = S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T
    (write v_t under key k_t, replacing what was stored there), then reads o_t = S_t q_t.
    As in the reference design: q, k, v pass through a causal depthwise convolution of
    width 4 and SiLU; q and k are L2-normalised; q is scaled by d_k^-1/2; each head's
    output is RMS-normalised before the output projection.
    beta_t = 2 sigmoid(w . x_t) in (0, 2) (Grazzi et al. 2025): with beta > 1 the factor
    I - beta k k^T has a negative eigenvalue, so the memory can flip, as our state can.
    With beta_max = 1 it is the original DeltaNet."""

    def __init__(self, d, n_heads, conv=4, beta_max=2.0):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.dk = n_heads, d // n_heads
        self.beta_max = beta_max
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.beta = nn.Linear(d, n_heads)
        self.conv = nn.ModuleList(nn.Conv1d(d, d, conv, groups=d, padding=conv - 1, bias=False)
                                  for _ in range(3))
        self.norm = RMSNorm(self.dk)
        self.o = nn.Linear(d, d)

    def _short_conv(self, x, i):                                     # causal, width `conv`
        T = x.shape[1]
        return F.silu(self.conv[i](x.transpose(1, 2))[..., :T].transpose(1, 2))

    def inputs(self, x):
        B, T, _ = x.shape
        split = lambda y: y.view(B, T, self.h, self.dk).transpose(1, 2)     # (B, H, T, dk)
        q = F.normalize(split(self._short_conv(self.q(x), 0)), dim=-1) * self.dk ** -0.5
        k = F.normalize(split(self._short_conv(self.k(x), 1)), dim=-1)
        v = split(self._short_conv(self.v(x), 2))
        beta = self.beta_max * torch.sigmoid(self.beta(x)).transpose(1, 2)  # (B, H, T)
        return q, k, v, beta

    def forward(self, x, chunk=16):
        """Chunked form of the delta rule (see delta_rule_chunked); the same outputs as
        forward_recurrent, up to rounding."""
        B, T, _ = x.shape
        q, k, v, beta = self.inputs(x)
        o = self.norm(delta_rule_chunked(q, k, v, beta, chunk))      # per-head RMSNorm
        return self.o(o.transpose(1, 2).reshape(B, T, -1))

    def forward_recurrent(self, x):
        """The delta rule one token at a time; used to check the chunked form."""
        B, T, _ = x.shape
        q, k, v, beta = self.inputs(x)
        n = B * self.h                                     # batch and heads as one batch dim
        flat = lambda y: y.reshape(n, T, -1).transpose(0, 1).unbind(0)      # T x (n, .)
        S = x.new_zeros(n, self.dk, self.dk)                                # (n, d_v, d_k)
        out = []
        for qt, kt, vt, bt in zip(flat(q), flat(k), flat(v), flat(beta)):
            u = bt * (vt - torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1))      # beta (v - S k)
            S = torch.baddbmm(S, u.unsqueeze(-1), kt.unsqueeze(1))          # S + u k^T
            out.append(torch.bmm(S, qt.unsqueeze(-1)).squeeze(-1))          # o = S q
        o = torch.stack(out, 1).view(B, self.h, T, self.dk)
        o = self.norm(o)                                                    # per-head RMSNorm
        return self.o(o.transpose(1, 2).reshape(B, T, -1))


class DeltaProductMixer(DeltaNetMixer):
    """DeltaProduct token mixing (Siems et al. 2025): n_h delta-rule steps per token,
        for j = 1..n_h:  S <- S + beta_tj (v_tj - S k_tj) k_tj^T,      then o_t = S q_t,
    so each token's transition is a product of n_h factors (I - beta_tj k_tj k_tj^T),
    like our running state.  Each step has its own key, value and beta, made from x_t by
    projections n_h times wider than DeltaNet's.  Computed as DeltaNet on a sequence
    n_h times longer, reading the output only after each token's last step."""

    def __init__(self, d, n_heads, n_h=2, conv=4, beta_max=2.0):
        super().__init__(d, n_heads, conv, beta_max)
        self.n_h = n_h
        self.k = nn.Linear(d, n_h * d, bias=False)
        self.v = nn.Linear(d, n_h * d, bias=False)
        self.beta = nn.Linear(d, n_h * n_heads)
        self.conv = nn.ModuleList(nn.Conv1d(c, c, conv, groups=c, padding=conv - 1, bias=False)
                                  for c in (d, n_h * d, n_h * d))

    def inputs(self, x):
        """q: (B, H, T, dk); k, v: (B, H, T*n_h, dk), step j of token t at t*n_h + j;
        beta: (B, H, T*n_h)."""
        B, T, _ = x.shape
        H, dk, n = self.h, self.dk, self.n_h
        q = F.normalize(self._short_conv(self.q(x), 0).view(B, T, H, dk).transpose(1, 2), dim=-1) * dk ** -0.5
        steps = lambda y: y.view(B, T, n, H, dk).permute(0, 3, 1, 2, 4).reshape(B, H, T * n, dk)
        k = F.normalize(steps(self._short_conv(self.k(x), 1)), dim=-1)
        v = steps(self._short_conv(self.v(x), 2))
        beta = self.beta_max * torch.sigmoid(self.beta(x)).view(B, T, n, H).permute(0, 3, 1, 2).reshape(B, H, T * n)
        return q, k, v, beta

    def _spread_q(self, q):
        """Put q_t at step t*n_h + n_h - 1 (after token t's last update), zeros elsewhere."""
        B, H, T, dk = q.shape
        qs = q.new_zeros(B, H, T, self.n_h, dk)
        qs[:, :, :, -1] = q
        return qs.reshape(B, H, T * self.n_h, dk)

    def forward(self, x, chunk=32):                          # 32 steps = 16 tokens per chunk
        B, T, _ = x.shape
        if x.device.type == "mps":  # Avoid backend-dependent triangular solves.
            return self.forward_recurrent(x)
        q, k, v, beta = self.inputs(x)
        o = delta_rule_chunked(self._spread_q(q), k, v, beta, chunk)
        o = o.view(B, self.h, T, self.n_h, self.dk)[:, :, :, -1]           # after each token's last step
        o = self.norm(o)
        return self.o(o.transpose(1, 2).reshape(B, T, -1))

    def forward_recurrent(self, x):
        """Token by token, n_h steps each, with the matrix formula; used for checking."""
        B, T, _ = x.shape
        q, k, v, beta = self.inputs(x)
        n = self.n_h
        I = torch.eye(self.dk, dtype=x.dtype, device=x.device)
        S = x.new_zeros(B, self.h, self.dk, self.dk)                        # (d_v, d_k)
        out = []
        for t in range(T):
            for j in range(n):
                kt, vt = k[:, :, t * n + j], v[:, :, t * n + j]
                bt = beta[:, :, t * n + j, None, None]
                S = S @ (I - bt * kt.unsqueeze(-1) @ kt.unsqueeze(-2)) + bt * vt.unsqueeze(-1) @ kt.unsqueeze(-2)
            out.append((S @ q[:, :, t].unsqueeze(-1)).squeeze(-1))
        o = self.norm(torch.stack(out, 2))
        return self.o(o.transpose(1, 2).reshape(B, T, -1))


# ------------------------------------------------------------- recurrent state
def affine_scan(A, b):
    """Parallel (Hillis-Steele) prefix scan of s_t = A_t s_{t-1} + b_t with s_{-1} = 0.

    The pair (A_t, b_t) is an affine map; composing two maps is associative:
        (A2, b2) o (A1, b1) = (A2 A1, A2 b1 + b2)
    so all T states come out of log2(T) batched matrix products instead of a
    T-step Python loop.  A: (B, T, n, n), b: (B, T, n)  ->  s: (B, T, n)."""
    T = A.shape[1]
    d = 1
    while d < T:
        A_cur, b_cur = A[:, d:], b[:, d:]
        A_prev, b_prev = A[:, :-d], b[:, :-d]
        new_A = A_cur @ A_prev
        new_b = (A_cur @ b_prev.unsqueeze(-1)).squeeze(-1) + b_cur
        A = torch.cat([A[:, :d], new_A], 1)
        b = torch.cat([b[:, :d], new_b], 1)
        d *= 2
    return b


def affine_scan_sequential(A, b):
    """The same s_t = A_t s_{t-1} + b_t, computed one step at a time (T matrix-vector
    products).  Gives the same states as affine_scan up to rounding; on a CPU with few
    cores it is faster, because it avoids the log2(T) rounds of n x n matrix products."""
    s = torch.zeros_like(b[:, 0])
    out = []
    for t in range(A.shape[1]):
        s = torch.einsum("bij,bj->bi", A[:, t], s) + b[:, t]
        out.append(s)
    return torch.stack(out, 1)


def affine_scan_factored(A, b):
    """Marker for RecurrentState.factored, which never forms A."""
    raise RuntimeError("used only as a marker")


SCAN = {"fn": affine_scan}
INIT = {"beta_bias": None}   # None: PyTorch's default init of the beta layer, as in the original runs


def set_scan(mode):
    """'parallel' (the prefix scan, as in the original runs), 'sequential' (forms A, then
    T matrix-vector steps) or 'factored' (T steps, Householder factors applied directly).
    All three compute the same states up to rounding."""
    SCAN["fn"] = {"parallel": affine_scan, "sequential": affine_scan_sequential,
                  "factored": affine_scan_factored}[mode]


class RecurrentState(nn.Module):
    """s_t = A(x_t) s_{t-1} + b(x_t).

    A(x_t) is a product of n_hh generalised Householder matrices
        A_t = prod_j (I - beta_j k_j k_j^T),   ||k_j|| = 1,  beta_j in (0, 2)
    (the DeltaProduct parameterisation).  Each factor has eigenvalues in (-1, 1], so the
    recurrence can never blow up, yet with beta -> 2 a factor is a reflection, which is
    exactly what is needed to flip a sign (parity) or swap two coordinates (a
    transposition, the building block of every permutation)."""

    def __init__(self, d, n_state=16, n_hh=4):
        super().__init__()
        self.n, self.hh = n_state, n_hh
        self.k = nn.Linear(d, n_hh * n_state)
        self.beta = nn.Linear(d, n_hh)
        self.b = nn.Linear(d, n_state)
        self.norm = RMSNorm(n_state)
        if INIT["beta_bias"] is not None:
            # start every factor near "keep" (beta = 2 sigmoid(bias) small), so the state
            # passes long stretches of tokens unchanged at the start of training
            nn.init.constant_(self.beta.bias, INIT["beta_bias"])

    def transition(self, x):
        B, T, _ = x.shape
        k = F.normalize(self.k(x).view(B, T, self.hh, self.n), dim=-1)
        beta = 2 * torch.sigmoid(self.beta(x))
        eye = torch.eye(self.n, device=x.device, dtype=x.dtype)
        A = eye.expand(B, T, self.n, self.n)
        for j in range(self.hh):
            kj = k[:, :, j]
            H = eye - beta[:, :, j, None, None] * kj.unsqueeze(-1) * kj.unsqueeze(-2)
            A = H @ A
        return A

    def forward(self, x):
        if SCAN["fn"] is affine_scan_factored:
            return self.norm(self.factored(x))
        s = SCAN["fn"](self.transition(x), self.b(x))
        return self.norm(s)

    def factored(self, x):
        """Same recurrence, one step at a time, applying each Householder factor to the
        state directly (H s = s - beta k (k.s)) instead of forming the n x n matrix A_t.
        O(T n_hh n) work instead of O(T log T n^3); the fastest form on a CPU."""
        B, T, _ = x.shape
        k = F.normalize(self.k(x).view(B, T, self.hh, self.n), dim=-1)
        beta = 2 * torch.sigmoid(self.beta(x))
        bb = self.b(x)
        s = torch.zeros(B, self.n, dtype=x.dtype, device=x.device)
        ks = k.permute(1, 2, 0, 3).unbind(0)               # T x (hh, B, n)
        betas = beta.permute(1, 2, 0).unsqueeze(-1).unbind(0)   # T x (hh, B, 1)
        out = []
        for kt, bt, ct in zip(ks, betas, bb.unbind(1)):
            for kj, bj in zip(kt.unbind(0), bt.unbind(0)):  # A_t = H_hh ... H_1: H_1 first
                s = torch.addcmul(s, kj, bj * (kj * s).sum(-1, keepdim=True), value=-1)
            s = s + ct
            out.append(s)
        return torch.stack(out, 1)


# --------------------------------------------------------------- pointer stack
class PointerStack(nn.Module):
    """The stack controller of Architecture 2 (steps 2-4 and 7 of the proposal).

    a_t  = softmax(W_a [x_t ; s_t ; r_{t-1}] + b_a)        (push, pop, no-op)
    p_t  = t (push) | P[p_{t-1}] (pop) | p_{t-1} (no-op)     pointer to the top token
    P[t] = p_{t-1}                                            link to the entry below
    u_t  = W_u [x_t ; s_t],   r_t = u_{p_t}                   read the top of the stack
    m_ti = 1 if token i is on the stack at time t             for stack-aware attention

    To train it with gradient descent the pointer is kept as a distribution pi_t over
    positions (a "superposition" of pointers).  With mode="hard" the controller takes the
    arg-max operation and pi_t is exactly one-hot, i.e. the discrete stack of the
    proposal; mode="soft" mixes the three outcomes with their probabilities;
    mode="st" uses the hard forward pass with straight-through (soft) gradients.
    Token 0 is a BOS sentinel that sits at the bottom of the stack (P[0] = 0)."""

    def __init__(self, d, n_state, d_stack=32, mode="soft"):
        super().__init__()
        self.ctrl = nn.Linear(d + n_state + d_stack, 3)
        self.u = nn.Linear(d + n_state, d_stack)
        self.mode = mode
        with torch.no_grad():  # start with a mild preference for no-op
            self.ctrl.bias.copy_(torch.tensor([0.0, 0.0, 1.0]))

    def forward(self, x, s, mode=None):
        mode = mode or self.mode
        if mode == "hard" and not torch.is_grad_enabled():
            return self.hard_inference(x, s)
        B, T, _ = x.shape
        U = self.u(torch.cat([x, s], -1))                          # (B, T, d_stack)
        eye = torch.eye(T, device=x.device, dtype=x.dtype)
        pi = eye[0].expand(B, T)                                    # pointer distribution
        m = eye[0].expand(B, T)                                     # on-stack membership
        r = U[:, 0]
        prev_ptrs = [eye[0].expand(B, T)]                           # P[0] = 0 (sentinel)
        if not torch.is_grad_enabled():
            # Inference: same arithmetic, but P lives in one preallocated buffer instead
            # of being re-stacked at every step (that copy made long inputs cubic in memory
            # traffic).  In-place writes are only safe without autograd.
            Pbuf = x.new_zeros(B, T, T)
            Pbuf[:, 0, 0] = 1
        pis, ms, rs, acts = [pi], [m], [r], [torch.zeros(B, 3, device=x.device)]
        for t in range(1, T):
            logits = self.ctrl(torch.cat([x[:, t], s[:, t], r], -1))
            a_soft = logits.softmax(-1)
            if mode == "soft":
                a = a_soft
            else:
                a_hard = F.one_hot(logits.argmax(-1), 3).to(x.dtype)
                a = a_hard if mode == "hard" else a_hard + a_soft - a_soft.detach()
            if torch.is_grad_enabled():
                P = torch.stack(prev_ptrs, 1)                       # (B, t, T): P[j] for j < t
                prev_ptrs.append(pi)                                # P[t] = p_{t-1}
            else:
                P = Pbuf[:, :t]
                Pbuf[:, t] = pi
            pop = torch.einsum("bj,bjk->bk", pi[:, :t], P)          # pi_{t-1} followed through P
            push = eye[t].expand(B, T)
            new_pi = a[:, :1] * push + a[:, 1:2] * pop + a[:, 2:3] * pi
            new_m = a[:, :1] * (m + push) + a[:, 1:2] * (m - pi) + a[:, 2:3] * m
            new_m = torch.cat([torch.ones_like(new_m[:, :1]), new_m[:, 1:].clamp(0, 1)], 1)
            pi, m = new_pi, new_m
            r = torch.einsum("bk,bkd->bd", pi, U)                   # r_t = u_{p_t}
            pis.append(pi); ms.append(m); rs.append(r); acts.append(a)
        R = torch.stack(rs, 1)                                      # (B, T, d_stack)
        M = torch.stack(ms, 1)                                      # (B, T, T): M[t, i] = m_ti
        self.last_actions = torch.stack(acts, 1).detach()
        return R, M

    @torch.no_grad()
    def hard_inference(self, x, s):
        """Exact discrete evaluation with integer predecessor pointers.
        Avoids the cubic dense predecessor calculation; membership/attention
        still require quadratic storage. No training gradients are changed."""
        B, T, _ = x.shape
        U = self.u(torch.cat([x, s], -1))
        rows = torch.arange(B, device=x.device)
        top = torch.zeros(B, dtype=torch.long, device=x.device)
        parents = torch.zeros(B, T, dtype=torch.long, device=x.device)
        membership = x.new_zeros(B, T)
        membership[:, 0] = 1
        M = x.new_zeros(B, T, T)
        M[:, 0] = membership
        R = [U[:, 0]]
        acts = [x.new_zeros(B, 3)]
        for t in range(1, T):
            logits = self.ctrl(torch.cat([x[:, t], s[:, t], R[-1]], -1))
            action = logits.argmax(-1)
            push, pop = action == 0, action == 1
            parents[:, t] = top
            membership[rows, top] = torch.where(pop & (top != 0), 0., membership[rows, top])
            membership[:, t] = push.to(x.dtype)
            top = torch.where(push, t, torch.where(pop, parents[rows, top], top))
            M[:, t] = membership
            R.append(U[rows, top])
            acts.append(F.one_hot(action, 3).to(x.dtype))
        self.last_actions = torch.stack(acts, 1)
        return torch.stack(R, 1), M


# ------------------------------------------------------------------ blocks
class Block(nn.Module):
    """kind = 'base' | 'state' | 'stack' | 'rnn' | 'deltanet' | 'deltaproduct'

    'rnn' is the State-Tracking block with attention removed: the same recurrent state,
    but [x_t ; s_t] goes through a linear map instead of attention, so the only way
    information moves between positions is the recurrence (a linear RNN, no attention).
    'deltanet' / 'deltaproduct' are the transformer block with attention replaced by
    DeltaNetMixer / DeltaProductMixer."""

    def __init__(self, d, n_heads, kind, n_state=16, n_hh=4, d_stack=32, stack_mode="soft", d_ff=None):
        super().__init__()
        self.kind = kind
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        d_in = d
        if kind in ("state", "stack", "rnn"):
            self.state = RecurrentState(d, n_state, n_hh)
            d_in += n_state
        if kind == "stack":
            self.stack = PointerStack(d, n_state, d_stack, stack_mode)
            self.lam = nn.Linear(d, n_heads)                        # lambda_t (one per head)
            d_in += d_stack
        if kind == "rnn":
            self.mix = nn.Linear(d_in, d)                           # replaces attention
        elif kind == "deltanet":
            self.mix = DeltaNetMixer(d, n_heads)                    # replaces attention
        elif kind == "deltaproduct":
            self.mix = DeltaProductMixer(d, n_heads)                # replaces attention
        else:
            self.attn = CausalAttention(d_in, d, n_heads)
        self.mlp = MLP(d, d_ff=d_ff)

    def forward(self, x, stack_mode=None):
        h = self.ln1(x)
        bias = None
        if self.kind in ("deltanet", "deltaproduct"):
            x = x + self.mix(h)
            return x + self.mlp(self.ln2(x))
        if self.kind == "rnn":
            x = x + self.mix(torch.cat([h, self.state(h)], -1))     # no token mixing but s_t
            return x + self.mlp(self.ln2(x))
        if self.kind == "base":
            z = h                                                   # z_t = x_t
        else:
            s = self.state(h)
            if self.kind == "state":
                z = torch.cat([h, s], -1)                           # z_t = [x_t ; s_t]
            else:
                R, M = self.stack(h, s, stack_mode)
                z = torch.cat([h, s, R], -1)                        # z_t = [x_t ; s_t ; r_t]
                lam = self.lam(h).transpose(1, 2)                   # (B, H, T)
                bias = lam.unsqueeze(-1) * M.unsqueeze(1)           # lambda_t * m_ti
        x = x + self.attn(z, bias)
        return x + self.mlp(self.ln2(x))


class SeqModel(nn.Module):
    def __init__(self, vocab, n_out, kind="base", d=64, n_heads=4, n_layers=2, **kw):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        # DP then attention, alternating for any number of layers.
        kinds = (["deltaproduct" if i % 2 == 0 else "base" for i in range(n_layers)]
                 if kind == "hybrid" else [kind] * n_layers)
        self.blocks = nn.ModuleList([Block(d, n_heads, k, **kw) for k in kinds])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)

    def forward(self, tokens, stack_mode=None):
        x = self.emb(tokens)
        for blk in self.blocks:
            x = blk(x, stack_mode)
        return self.head(self.ln(x))


class LSTMModel(nn.Module):
    """A standard 2-layer LSTM language model: embedding -> LSTM -> LayerNorm -> linear head.
    hidden=88 gives about the same parameter count as the 2-layer State-Tracking
    Transformer at width 64 (about 117k on the parity task)."""

    def __init__(self, vocab, n_out, d=64, hidden=88, n_layers=2, **kw):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.lstm = nn.LSTM(d, hidden, num_layers=n_layers, batch_first=True)
        self.ln = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, tokens, stack_mode=None):
        y, _ = self.lstm(self.emb(tokens))
        return self.head(self.ln(y))


class FieldEmbedding(nn.Module):
    """Embeds a token as the sum of one vector per part (kind, notebook, shuffle, key,
    value) instead of one vector per whole token.  `fields` is the task's table of part
    indices, -1 where a token has no such part.  The key table is shared by entries and
    stream tokens, since it is the same symbol in both."""

    def __init__(self, fields, d):
        super().__init__()
        self.register_buffer("fields", torch.as_tensor(fields), persistent=False)
        sizes = [int(c.max()) + 1 for c in fields.T]
        self.tables = nn.ModuleList(nn.Embedding(n + 1, d, padding_idx=n) for n in sizes)
        self.sizes = sizes

    def forward(self, tokens):
        f = self.fields[tokens]                                     # (B, T, 5)
        out = 0
        for i, (tab, n) in enumerate(zip(self.tables, self.sizes)):
            idx = f[..., i]
            out = out + tab(torch.where(idx < 0, torch.full_like(idx, n), idx))
        return out


def build_model(kind, vocab, n_out, d=64, n_layers=2, fields=None, hidden=88, d_ff=None, **kw):
    """kind: 'base' (Transformer), 'state' (State-Tracking Transformer), 'stack',
    'rnn' (the same recurrence without attention), 'deltanet', 'deltaproduct' or 'lstm'.  With `fields` (a task's
    table of token parts) the token embedding is a FieldEmbedding.  `hidden` is the LSTM's
    hidden size and `d_ff` the feed-forward width of the other models (default 4 d); both
    are only changed to match parameter counts (code/match_params.py)."""
    if kind == "lstm":
        model = LSTMModel(vocab, n_out, d=d, hidden=hidden, n_layers=n_layers)
    else:
        model = SeqModel(vocab, n_out, kind, d=d, n_layers=n_layers, d_ff=d_ff, **kw)
    if fields is not None:
        model.emb = FieldEmbedding(fields, d)
    return model


ARCHS = {
    "Transformer": "base",
    "State-Tracking Transformer": "state",
    "Hierarchical State-Tracking Transformer": "stack",
    "DeltaProduct + Transformer": "hybrid",
    "Recurrence only (no attention)": "rnn",
    "DeltaNet": "deltanet",
    "DeltaProduct": "deltaproduct",
    "LSTM": "lstm",
}
