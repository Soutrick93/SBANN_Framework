#!/usr/bin/env python3
"""
Figure S7 - operating concentration window of the SBANN response functions.

Plots the high-pass (HP) and low-pass (LP) Hill response functions against input
AHL concentration and shades the operating window (10^-10 to 10^-6 M). Both
responses vary only inside the window and are flat (basal or saturated) outside
it, which is the justification for confining inputs and inter-layer signals to
this band.

HP and LP parameters are the Table 1 values.

Run:
    python draw_figure_S7_operating_window.py
Outputs:
    Figure_S7.pdf  and  Figure_S7.png   (written next to the script)
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# ----- publication style (Arial, grey axes, outward ticks, editable PDF) -----
for fam in ("Arial", "Liberation Sans", "DejaVu Sans"):
    try:
        mpl.font_manager.findfont(fam, fallback_to_default=False)
        mpl.rcParams["font.family"] = fam
        break
    except Exception:
        continue
mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular",
    "axes.edgecolor": "#9A9A9A", "axes.linewidth": 1.1,
    "xtick.color": "#9A9A9A", "ytick.color": "#9A9A9A",
    "axes.labelcolor": "#222222", "text.color": "#222222",
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 6, "ytick.major.size": 6,
    "axes.labelsize": 16, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12,
})
ORANGE, BLUE, GREY = "#E8873A", "#2E6E9E", "#8A8A8A"

# ----- Hill response parameters (Table 1) -----
HPmin, HPmax, KH, nH = 10**2.57, 10**6.13, 3.53e-9, 2.532   # high-pass
LPmin, LPmax, KL, nL = 10**3.05, 10**5.37, 7.26e-8, 2.11    # low-pass

# operating window and full (old) sampling range, in log10 M
WIN_LO, WIN_HI = -10, -6
FULL_LO, FULL_HI = -15, -2

x = np.logspace(FULL_LO, FULL_HI, 2000)
HP = HPmin + (HPmax - HPmin) * x**nH / (KH**nH + x**nH)      # high-pass Hill
LP = LPmin + (LPmax - LPmin) * KL**nL / (KL**nL + x**nL)     # low-pass Hill
lx = np.log10(x)

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axvspan(WIN_LO, WIN_HI, color=ORANGE, alpha=0.12,
           label="operating window (10$^{-10}$–10$^{-6}$ M)")
ax.plot(lx, np.log10(HP), color=ORANGE, lw=2.4, label="HP (high-pass)")
ax.plot(lx, np.log10(LP), color=BLUE,   lw=2.4, label="LP (low-pass)")
ax.axvline(WIN_LO, color=GREY, lw=1, ls="--")
ax.axvline(WIN_HI, color=GREY, lw=1, ls="--")

ax.annotate("flat / saturated\n(no information)", xy=(-13.6, 3.25),
            fontsize=10.5, color="#777777", ha="center")
ax.annotate("flat / saturated", xy=(-4.3, 4.2),
            fontsize=10.5, color="#777777", ha="center")
ax.text(-8.0, 2.45, "inputs confined here",
        fontsize=11, color=ORANGE, ha="center", fontweight="bold")

ax.set_xlabel("input AHL concentration (log$_{10}$ M)")
ax.set_ylabel("reporter output (log$_{10}$)")
ax.set_xlim(FULL_LO, FULL_HI)
ax.set_ylim(2.3, 6.4)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.46))

fig.tight_layout()
fig.savefig("Figure_S7.pdf", bbox_inches="tight")
fig.savefig("Figure_S7.png", dpi=160, bbox_inches="tight")
print("wrote Figure_S7.pdf and Figure_S7.png")