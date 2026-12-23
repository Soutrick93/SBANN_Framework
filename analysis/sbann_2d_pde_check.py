#!/usr/bin/env python3
"""
2-D diffusion check for the SBANN weight model.

Two independent, self-contained checks are produced in one figure:

  Panel A  -- PDE residual (the maths).
      Confirms that the separable weight used in the paper,
          W(dx,dy) = erfc( dx / (2*sqrt(D t)) ) * erfc( dy / (2*sqrt(D t)) ),
      is an EXACT solution of the 2-D diffusion equation
          dC/dt = D ( d2C/dx2 + d2C/dy2 ).
      Because the 2-D diffusion operator separates, a product of two 1-D
      solutions solves the full 2-D equation. The panel evaluates both sides
      from the analytic derivatives on a grid and plots dC/dt against
      D*laplacian(C). They fall on the line y = x to machine precision.

  Panel B  -- physical fidelity (the modelling).
      Solves the 2-D diffusion equation numerically from a finite circular
      colony source (Dirichlet, C = 1 on the disc, zero far field) and
      compares the resulting weight-versus-distance profile with the
      separable erfc model evaluated on-axis and on-diagonal. This shows the
      weight is monotonic and graded in every direction, and that the
      isotropic numerical field lies inside the envelope set by the
      separable form's on-axis and on-diagonal profiles.

Run:
    python sbann_2d_pde_check.py

Outputs (written next to the script):
    Figure_S7_pde_check.pdf
    sbann_2d_pde_check.csv      (distance, numerical, erfc-axis, erfc-diagonal)
    the maximum PDE residual is printed to the terminal

Runtime: the default grid finishes in well under a minute on a laptop.
Lower NUM_RES_MM / shrink DOMAIN_MM for a quick pass, raise for more accuracy.
"""

import numpy as np
from scipy.special import erfc
import matplotlib as mpl
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# Parameters (match the manuscript)
# ----------------------------------------------------------------------
D          = 5e-10        # diffusion coefficient, m^2 / s
T_EFF      = 3.2e4        # effective assay time, s  (~9 h)
S          = 2*np.sqrt(D*T_EFF)      # diffusion length scale (m); ~8 mm
MM         = 1e-3

# numerical (Panel B) controls
DOMAIN_MM  = 30.0         # half-width of the square domain, mm
NUM_RES_MM = 0.15         # grid spacing, mm  (0.15 is a good laptop default)
COLONY_A_MM = 0.75        # colony (disc source) radius, mm
R_MAX_MM   = 25.0         # largest distance plotted, mm
CFL        = 0.20         # time-step safety factor (explicit FTCS, <0.25)

# ----------------------------------------------------------------------
# Publication style (Arial, grey axes, outward ticks, editable PDF)
# ----------------------------------------------------------------------
def apply_style():
    for fam in ("Arial", "Liberation Sans", "DejaVu Sans"):
        try:
            mpl.font_manager.findfont(fam, fallback_to_default=False)
            mpl.rcParams["font.family"] = fam
            break
        except Exception:
            continue
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.default": "regular",
        "axes.edgecolor": "#9A9A9A", "axes.linewidth": 1.1,
        "xtick.color": "#9A9A9A", "ytick.color": "#9A9A9A",
        "axes.labelcolor": "#222222", "text.color": "#222222",
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 7, "ytick.major.size": 7, "axes.linewidth": 1.2,
        "axes.labelsize": 22, "xtick.labelsize": 18, "ytick.labelsize": 18,
        "legend.fontsize": 16, "figure.dpi": 120,
    })

ORANGE, BLUE, GREY = "#E8873A", "#2E6E9E", "#8A8A8A"

# ----------------------------------------------------------------------
# Separable weight and its analytic derivatives
# ----------------------------------------------------------------------
def W_sep(dx, dy):
    return erfc(dx/S) * erfc(dy/S)

def _derfc(u):                       # d/du erfc(u)
    return -2.0/np.sqrt(np.pi) * np.exp(-u*u)

def dCdt_analytic(x, y, t):
    s = 2*np.sqrt(D*t); X = x/s; Y = y/s
    # dX/dt = -X/(2t); dC/dt = erfc(Y) erfc'(X) dX/dt + erfc(X) erfc'(Y) dY/dt
    return (erfc(Y)*_derfc(X)*(-X/(2*t)) + erfc(X)*_derfc(Y)*(-Y/(2*t)))

def D_laplacian_analytic(x, y, t):
    s = 2*np.sqrt(D*t); X = x/s; Y = y/s
    # d2/dx2 erfc(X) = (4X/(sqrt(pi) s^2)) e^{-X^2}
    Cxx = erfc(Y) * (4*X/(np.sqrt(np.pi)*s*s)) * np.exp(-X*X)
    Cyy = erfc(X) * (4*Y/(np.sqrt(np.pi)*s*s)) * np.exp(-Y*Y)
    return D*(Cxx + Cyy)

# ----------------------------------------------------------------------
# Panel A data: residual of the analytic field
# ----------------------------------------------------------------------
def residual_check():
    g = np.linspace(0.3*MM, R_MAX_MM*MM, 60)      # avoid the exact origin
    X, Y = np.meshgrid(g, g)
    lhs = dCdt_analytic(X, Y, T_EFF).ravel()
    rhs = D_laplacian_analytic(X, Y, T_EFF).ravel()
    scale = np.max(np.abs(rhs)) + 1e-300
    max_rel = np.max(np.abs(lhs - rhs)) / scale
    return lhs, rhs, max_rel

# ----------------------------------------------------------------------
# Panel B data: finite-difference 2-D diffusion from a disc source
# ----------------------------------------------------------------------
def numerical_field():
    dx = NUM_RES_MM*MM
    half = DOMAIN_MM*MM
    n = int(round(2*half/dx)) + 1
    ax = np.linspace(-half, half, n)
    XX, YY = np.meshgrid(ax, ax)
    RR = np.sqrt(XX*XX + YY*YY)
    disc = RR <= (COLONY_A_MM*MM)

    dt = CFL*dx*dx/(4*D)
    nsteps = int(np.ceil(T_EFF/dt))
    dt = T_EFF/nsteps
    lam = D*dt/(dx*dx)

    C = np.zeros((n, n), dtype=np.float64)
    C[disc] = 1.0
    for step in range(nsteps):
        lap = (-4*C
               + np.roll(C, 1, 0) + np.roll(C, -1, 0)
               + np.roll(C, 1, 1) + np.roll(C, -1, 1))
        C += lam*lap
        C[disc] = 1.0            # held source
        C[0, :] = C[-1, :] = C[:, 0] = C[:, -1] = 0.0   # far-field sink
        if (step+1) % max(1, nsteps//10) == 0:
            print(f"  FD step {step+1}/{nsteps}")

    # azimuthal average -> radial profile
    r_edges = np.arange(0, R_MAX_MM*MM + dx, dx)
    r_cent = 0.5*(r_edges[:-1] + r_edges[1:])
    idx = np.digitize(RR.ravel(), r_edges) - 1
    Cf = C.ravel()
    prof = np.full(len(r_cent), np.nan)
    for i in range(len(r_cent)):
        m = idx == i
        if m.any():
            prof[i] = Cf[m].mean()
    return r_cent, prof

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    apply_style()
    print("diffusion length 2*sqrt(D t) = %.2f mm" % (S/MM))

    lhs, rhs, max_rel = residual_check()
    print("max relative PDE residual |dC/dt - D*lap(C)| / max|D*lap(C)| = %.2e" % max_rel)

    print("running 2-D finite-difference solve ...")
    r, prof = numerical_field()
    r_mm = r/MM
    w_axis = erfc(r/S)                       # separable, on-axis (dy=0)
    w_diag = erfc(r/(np.sqrt(2)*S))**2       # separable, on-diagonal

    # save numbers
    import csv
    with open("sbann_2d_pde_check.csv", "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["distance_mm", "numerical_disc", "erfc_axis", "erfc_diagonal"])
        for i in range(len(r_mm)):
            wtr.writerow([f"{r_mm[i]:.4f}", f"{prof[i]:.6f}",
                          f"{w_axis[i]:.6f}", f"{w_diag[i]:.6f}"])

    # ---- figure ----
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.5, 5.4))

    # Panel A: dC/dt vs D*lap(C)
    axA.scatter(rhs, lhs, s=36, color=BLUE, edgecolors="none", alpha=0.75)
    lim = [min(rhs.min(), lhs.min()), max(rhs.max(), lhs.max())]
    axA.plot(lim, lim, color=GREY, lw=1.6, ls="--")
    axA.set_xlabel(r"$D\,\nabla^2 C$  (1/s)")
    axA.set_ylabel(r"$\partial C/\partial t$  (1/s)")
    axA.set_title("A", loc="left", fontsize=20, fontweight="bold", color="#222222")
    axA.text(0.04, 0.90, "max residual = %.0e" % max_rel,
             transform=axA.transAxes, fontsize=14, color="#555555")
    axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)

    # Panel B: weight vs distance
    axB.fill_between(r_mm, w_diag, w_axis, color=ORANGE, alpha=0.18,
                     label="separable erfc envelope")
    axB.plot(r_mm, w_axis, color=ORANGE, lw=2.6, label="erfc, on-axis")
    axB.plot(r_mm, w_diag, color=ORANGE, lw=2.6, ls="--", label="erfc, on-diagonal")
    axB.plot(r_mm, prof, color=BLUE, lw=2.8, label="2-D numerical (disc source)")
    axB.set_xlabel("distance from source (mm)")
    axB.set_ylabel("normalized weight")
    axB.set_xlim(0, R_MAX_MM); axB.set_ylim(0, 1.02)
    axB.set_title("B", loc="left", fontsize=20, fontweight="bold", color="#222222")
    axB.legend(frameon=False, loc="upper right")
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig("Figure_S8.pdf", bbox_inches="tight")
    fig.savefig("Figure_S8.png", dpi=160, bbox_inches="tight")
    print("wrote Figure_S8.pdf / .png and sbann_2d_pde_check.csv")

if __name__ == "__main__":
    main()
