"""Figure 1: diagram of one STT layer; the dashed parts are HSTT only. Needs no data.

    python figures/figure1_architecture.py        ->  figures/output/figure1_architecture.png
"""
from common import folders, plt

RESULTS, OUT = folders(__doc__)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(6.2, 5.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 10.6); ax.axis("off")

def box(x, y, w, h, text, fill="white", dashed=False, bold=False):
    p = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                       fc=fill, ec="black", lw=1.0, ls=(0, (4, 2.5)) if dashed else "-")
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5, fontweight="bold" if bold else "normal")
    return (x, y, w, h)

def arrow(p, q, dashed=False, rad=0.0):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="black",
                        ls=(0, (4, 2.5)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)

GRAY, LIGHT = "#e3e3e3", "#f3f3f3"
# layer frame
frame = FancyBboxPatch((0.35, 1.0), 9.3, 8.25, boxstyle="round,pad=0.02,rounding_size=0.2",
                       fc="none", ec="#7a7a7a", lw=0.8)
ax.add_patch(frame)
ax.text(0.55, 9.0, "one layer (×2)", fontsize=8.5, color="#555555", style="italic")

# input
ax.text(5, 0.35, r"token $x_t$", ha="center", va="center", fontsize=10)
arrow((5, 0.6), (5, 1.45))
box(5, 1.75, 2.2, 0.55, "LayerNorm")

# branches: h_t straight up (left), state (middle), stack (right, HSTT)
yb = 3.75
arrow((5, 2.03), (5, 2.75))
ax.plot([1.6, 8.1], [2.75, 2.75], color="black", lw=0.9)
ax.plot([1.6, 1.6], [2.75, 6.05], color="black", lw=0.9)
arrow((1.6, 6.05), (2.7, 6.05))
ax.text(1.35, 4.3, r"$h_t$", fontsize=10, ha="right")
arrow((5, 2.75), (5, yb - 0.65))
arrow((8.1, 2.75), (8.1, yb - 0.6), dashed=True)
box(5, yb, 3.1, 1.3, "recurrent state\n" + r"$s_t = A_t\, s_{t-1} + b_t$" + "\n" + r"$A_t=\prod_{j=1}^{4}(I-\beta_{t,j}k_{t,j}k_{t,j}^{\top})$",
    fill=GRAY)
box(8.1, yb, 2.3, 1.2, "pointer stack\npush / pop / no-op\n" + r"read $r_t$", fill=LIGHT, dashed=True)
# recurrence loop on left side of state box
arrow((3.45, yb - 0.3), (3.45, yb + 0.3), rad=-1.4)
ax.text(2.95, yb, r"$s_{t-1}$", fontsize=9, color="#444444", va="center", ha="right")

# state norm
box(5, 5.05, 2.2, 0.5, "RMSNorm  " + r"$\bar s_t$")
arrow((5, yb + 0.65), (5, 4.8))
# state feeds the stack controller (HSTT)
arrow((6.1, 5.05), (7.55, yb + 0.6), dashed=True)
# concat
yc = 6.05
box(5, yc, 4.6, 0.6, r"concatenate  $z_t = [\,h_t;\ \bar s_t;\ r_t\,]$", fill="white")
arrow((5, 5.3), (5, yc - 0.3))
arrow((8.65, yb + 0.6), (7.0, yc - 0.3), dashed=True)

# attention
ya = 7.25
arrow((5, yc + 0.3), (5, ya - 0.35))
box(5, ya, 4.6, 0.7, r"causal self-attention  ($Q, K, V$ from $z_t$)", fill=GRAY)
box(8.55, ya, 1.55, 0.6, r"+ $\lambda_t m_{t,i}$" + "\nstack bias", fill=LIGHT, dashed=True)
arrow((7.77, ya), (7.32, ya), dashed=True)

# FFN
yf = 8.45
arrow((5, ya + 0.35), (5, yf - 0.3))
box(5, yf, 3.0, 0.6, "feed-forward (GELU)")
ax.text(6.65, 7.85, "+ residuals", fontsize=8, color="#555555")
arrow((5, yf + 0.3), (5, 9.75))
ax.text(5, 10.05, "prediction (linear + softmax)", ha="center", fontsize=10)

# legend
ax.add_patch(FancyBboxPatch((0.7, 9.45), 0.5, 0.28, boxstyle="round,pad=0.01", fc=LIGHT, ec="black", lw=0.9, ls=(0, (4, 2.5))))
ax.text(1.35, 9.59, "HSTT only", va="center", fontsize=8.5)
fig.tight_layout(pad=0.2)
fig.savefig(OUT / "figure1_architecture.png", dpi=300)
print("wrote", OUT / "figure1_architecture.png")
