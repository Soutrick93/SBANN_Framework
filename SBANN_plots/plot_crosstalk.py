#!/usr/bin/env python3
"""
Figure S6 - off-pathway coupling (crosstalk), annotated.

Shows the all-pairs diffusion-weight matrix for one optimized layout. The cells
that belong to the designed feed-forward path (input -> hidden -> output) are
outlined, every other off-diagonal cell is off-pathway coupling (crosstalk) that
distinct orthogonal quorum-sensing channels would suppress. The self-diagonal is
masked because a colony has no weight to itself.

Plug in a real layout with --positions (an .npy holding [x, y] in grid units) and
set --num-inputs / --nhidden1 / --nhidden2 to match. With no positions a
representative valid layout is used so the figure is runnable stand-alone.

Run:
    python plot_crosstalk.py
    python plot_crosstalk.py --positions nand_positions.npy --num-inputs 2 --nhidden1 2
Outputs:
    Figure_S6.pdf  and  Figure_S6.png
"""
import argparse
import numpy as np
from scipy.special import erfc
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ----- parameters (Table 1) -----
D   = 5e-10          # m^2/s
T   = 3.2e4          # s
SG  = 1e-4           # m per grid unit
S   = 2*np.sqrt(D*T) # diffusion length (m)

# ----- style -----
for fam in ("Arial", "Liberation Sans", "DejaVu Sans"):
    try:
        mpl.font_manager.findfont(fam, fallback_to_default=False)
        mpl.rcParams["font.family"] = fam; break
    except Exception:
        continue
mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular",
    "axes.edgecolor": "#9A9A9A", "axes.linewidth": 1.1,
    "xtick.color": "#9A9A9A", "ytick.color": "#9A9A9A",
    "axes.labelcolor": "#222", "text.color": "#222",
    "xtick.direction": "out", "ytick.direction": "out",
    "axes.labelsize": 15, "xtick.labelsize": 12, "ytick.labelsize": 12})

def pairwise_W(x, y):
    """Full ordered all-pairs weight matrix, W[d,s] = coupling s -> d."""
    x = np.asarray(x, float)*SG; y = np.asarray(y, float)*SG
    dx = np.abs(x[:, None] - x[None, :])     # [target, source]
    dy = np.abs(y[:, None] - y[None, :])
    return erfc(dx/S)*erfc(dy/S)

def pathway_mask(ni, nh1, nh2, n):
    m = np.zeros((n, n), bool)
    i0 = 0
    inp = range(i0, ni); i0 += ni
    h1 = range(i0, i0+nh1); i0 += nh1
    if nh2 > 0:
        h2 = range(i0, i0+nh2); i0 += nh2
    out = [n-1]
    def c(src, dst):
        for s in src:
            for d in dst:
                m[d, s] = True
    c(inp, h1)
    if nh2 > 0:
        c(h1, h2); c(h2, out)
    else:
        c(h1, out)
    return m

def labels_for(ni, nh1, nh2, n):
    lab = [f"I{i+1}" for i in range(ni)]
    lab += [f"H1.{i+1}" for i in range(nh1)] if nh2 > 0 else [f"H{i+1}" for i in range(nh1)]
    lab += [f"H2.{i+1}" for i in range(nh2)]
    lab += ["Out"]
    return lab

def representative_layout():
    # 2 inputs, 2 hidden (LP,LP), 1 output (HP); units of 0.1 mm
    x = np.array([120, 120, 150, 150, 230], float)
    y = np.array([180,  60, 150,  90, 115], float)
    return x, y, 2, 2, 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default=None, help=".npy with [x, y] in grid units")
    ap.add_argument("--num-inputs", type=int, default=2)
    ap.add_argument("--nhidden1", type=int, default=2)
    ap.add_argument("--nhidden2", type=int, default=0)
    ap.add_argument("--out", default="Figure_S6")
    a = ap.parse_args()

    if a.positions:
        arr = np.load(a.positions, allow_pickle=True)
        x = np.asarray(arr[0], float); y = np.asarray(arr[1], float)
        ni, nh1, nh2 = a.num_inputs, a.nhidden1, a.nhidden2
    else:
        x, y, ni, nh1, nh2 = representative_layout()
    n = len(x)

    W = pairwise_W(x, y)
    on = pathway_mask(ni, nh1, nh2, n)
    Wm = np.ma.array(np.log10(W), mask=np.eye(n, dtype=bool))   # mask self-diagonal

    # crosstalk ratio: typical off-pathway vs on-pathway coupling
    off = (~on) & (~np.eye(n, dtype=bool))
    rho = np.median(W[off]) / np.median(W[on])

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    cmap = plt.cm.viridis.copy(); cmap.set_bad("#DcDcDc")
    im = ax.imshow(Wm, cmap=cmap)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"log$_{10}$ coupling weight $W$", fontsize=14)
    cb.outline.set_visible(False)

    # outline the designed feed-forward cells
    for d in range(n):
        for s in range(n):
            if on[d, s]:
                ax.add_patch(Rectangle((s-0.5, d-0.5), 1, 1, fill=False,
                                       edgecolor="#D1495B", lw=2.4))
    # legend proxies
    ax.add_patch(Rectangle((-0.5, -0.5), 0, 0, fill=False, edgecolor="#D1495B",
                           lw=2.4, label="designed feed-forward path"))
    ax.plot([], [], "s", color="#DcDcDc", ms=10, label="self (no weight)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.46, 1.0), frameon=False, fontsize=11)

    lab = labels_for(ni, nh1, nh2, n)
    ax.set_xticks(range(n)); ax.set_xticklabels(lab)
    ax.set_yticks(range(n)); ax.set_yticklabels(lab)
    ax.set_xlabel("source colony"); ax.set_ylabel("target colony")
    ax.set_title(f"off-pathway / on-pathway coupling ratio  "
                 r"$\rho \approx$ " + f"{rho:.2f}", fontsize=12, color="#444", pad=10)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)

    fig.tight_layout()
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=160, bbox_inches="tight")
    print(f"wrote {a.out}.pdf / .png  (rho = {rho:.3f})")

if __name__ == "__main__":
    main()
