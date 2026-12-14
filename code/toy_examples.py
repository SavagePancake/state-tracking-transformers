"""Reproduce the worked toy examples from architecture_explainer.pdf.

python code/toy_examples.py

Every number printed here appears in the PDF. Examples E, F and H run the real
model code (affine_scan and PointerStack from models.py), not a re-implementation.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from models import affine_scan, PointerStack

np.set_printoptions(precision=3, suppress=True)
torch.set_printoptions(precision=3, sci_mode=False)


def header(title):
    print("\n" + "=" * 72 + "\n" + title + "\n" + "=" * 72)


# --------------------------------------------------------------------------- B
header("Toy example B: parity with a one-number state")
bits = [1, 0, 1, 1]
s = 1.0                                   # the start token sets s_0 = 1
print(f"t=0  start        s=+1  parity=0")
for t, x in enumerate(bits, 1):
    A = -1.0 if x == 1 else 1.0           # A(1) = -1 flips the sign, A(0) = +1 keeps it
    s = A * s                             # b = 0
    print(f"t={t}  x={x}  A={A:+.0f}  s={s:+.0f}  parity={(1 - s) / 2:.0f}")

# --------------------------------------------------------------------------- C
header("Toy example C: the shell game with a three-number state")
I3 = np.eye(3)


def swap(i, j):
    P = I3.copy()
    P[[i, j]] = P[[j, i]]
    return P


moves = [("swap 1&2", swap(0, 1)), ("swap 2&3", swap(1, 2)), ("swap 1&3", swap(0, 2)), ("swap 1&2", swap(0, 1))]
s = np.array([1.0, 0, 0])
print("t=0  start      s =", s, " ball under cup", s.argmax() + 1)
for t, (name, A) in enumerate(moves, 1):
    s = A @ s
    print(f"t={t}  {name}  s =", s, " ball under cup", s.argmax() + 1)
s0 = np.array([1.0, 0, 0])
print("order matters: swap 1&2 then 2&3 ->", (swap(1, 2) @ swap(0, 1) @ s0).argmax() + 1,
      "| swap 2&3 then 1&2 ->", (swap(0, 1) @ swap(1, 2) @ s0).argmax() + 1)

# --------------------------------------------------------------------------- D
header("Toy example D: a Householder reflection is a swap")
k = np.array([1.0, -1.0, 0.0]) / math.sqrt(2)
H = I3 - 2 * np.outer(k, k)
print("k k^T =\n", np.outer(k, k))
print("I - 2 k k^T =\n", H.round(10))
print("equals swap 1&2:", np.allclose(H, swap(0, 1)))
C = swap(1, 2) @ swap(0, 1)
print("swap 2&3 . swap 1&2 =\n", C)
print("ball moves: " + ", ".join(f"{j + 1}->{C[:, j].argmax() + 1}" for j in range(3)))
print("eigenvalues:", np.round(np.linalg.eigvals(C), 3))
print("one factor I - beta k k^T, eigenvalue along k for beta = 0, .5, 1, 1.5, 2:",
      [round(1 - b, 2) for b in (0, 0.5, 1, 1.5, 2)])

# --------------------------------------------------------------------------- E
header("Toy example E: the parity steps combined with the parallel scan")
steps = [(1.0, 1.0), (-1.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (-1.0, 0.0)]   # start token, then 1 0 1 1


def combine(earlier, later):
    (A1, b1), (A2, b2) = earlier, later
    return (A2 * A1, A2 * b1 + b2)


left = combine(steps[1], steps[2])
right = combine(steps[3], steps[4])
total = combine(left, right)
print("pair (steps 1,2):", left, " pair (steps 3,4):", right, " all four:", total)
print("s_4 = A * s_0 + b =", total[0] * 1.0 + total[1])
A = torch.tensor([a for a, _ in steps]).view(1, -1, 1, 1)
b = torch.tensor([bb for _, bb in steps]).view(1, -1, 1)
print("affine_scan from models.py gives every prefix:", affine_scan(A, b).flatten().tolist())

# --------------------------------------------------------------------------- F
header("Toy example F: running the stack on ( [ ] ( ) )")
names = "([{)]}∅"                       # tokens 0-2 open, 3-5 close, 6 = start token
seq = [6, 0, 1, 4, 0, 3, 3]
ps = PointerStack(d=7, n_state=1, d_stack=7, mode="hard")
with torch.no_grad():                    # hand-set controller: push on open, pop on close
    ps.ctrl.weight.zero_(); ps.ctrl.bias.zero_()
    ps.ctrl.weight[0, 0:3] = 10.0
    ps.ctrl.weight[1, 3:6] = 10.0
    ps.ctrl.bias[2] = 1.0
    ps.u.weight.zero_(); ps.u.bias.zero_()
    ps.u.weight[:, :7] = torch.eye(7)    # u_t = one-hot of token t's type
x = F.one_hot(torch.tensor([seq]), 7).float()
s = torch.zeros(1, len(seq), 1)
ops = ["push", "pop", "no-op"]
with torch.no_grad():
    R, M = ps(x, s, "hard")
for t in range(len(seq)):
    op = "-" if t == 0 else ops[ps.last_actions[0, t].argmax()]
    on_stack = [i for i in range(len(seq)) if M[0, t, i] > 0.5]
    top = names[R[0, t].argmax()]
    print(f"t={t}  token {names[seq[t]]}  op={op:5s}  top of stack = {top if top != '∅' else 'empty'}"
          f"  on stack: {on_stack}")

# --------------------------------------------------------------------------- G
header("Toy example G: the stack-aware attention bonus at step 5")
e = np.array([0.2, 0.5, 0.4, 0.1, 0.9, 0.3])
m = M[0, 5, :6].numpy()
lam = 2.0
softmax = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
print("m_5 =", m)
print("weights without bonus (%):", (100 * softmax(e)).round(0))
print("weights with +lambda*m (%):", (100 * softmax(e + lam * m)).round(0))

# --------------------------------------------------------------------------- H
header("Toy example H: one soft step (a_3 = 0.1 push, 0.8 pop, 0.1 no-op)")
ps_soft = PointerStack(d=7, n_state=1, d_stack=7, mode="soft")
ps_soft.load_state_dict(ps.state_dict())
with torch.no_grad():
    ps_soft.ctrl.weight[1, 3:6] = math.log(8)   # softmax(0, ln 8, 0) = (0.1, 0.8, 0.1)
    ps_soft.ctrl.bias.zero_()
    R, _ = ps_soft(x[:, :4], s[:, :4], "soft")
print("a_3 =", ps_soft.last_actions[0, 3].numpy().round(3))
print("r_3 by token type ( [ { ) ] } ∅ :", R[0, 3].numpy().round(3),
      " = 0.8 u_1 '(' + 0.1 u_2 '[' + 0.1 u_3 ']'")
