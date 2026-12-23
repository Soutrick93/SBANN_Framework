# ==============================================================================
# CROSSTALK_ANALYSIS.PY
# ==============================================================================
# The SBANN model builds only the ASSIGNED feed-forward connections
# (input -> hidden1 -> [hidden2] -> output), whereas in a real plate every
# colony's AHL diffuses to every other colony. This script quantifies the
# neglected off-pathway coupling for a given layout:
#
#   1. It builds the full all-pairs diffusion-weight matrix W (weights.py).
#   2. It separates the entries into ON-pathway (the connections the network
#      actually uses) and OFF-pathway (everything else: skip, within-layer,
#      backward, input<->input, etc.).
#   3. It reports the distribution of each and the crosstalk ratio
#         rho = (typical off-pathway weight) / (typical on-pathway weight),
#      and saves a heatmap of W.
#
# Usage
# -----
#   python crosstalk_analysis.py --module logic
#   python crosstalk_analysis.py --module kirc --positions-x kirc_classifier_x_positions.npy \
#                                              --positions-y kirc_classifier_y_positions.npy
#
# If no saved positions are supplied, a random VALID layout (respecting the
# module's min_distance) is generated so the script is runnable stand-alone.
# Point it at the optimised positions saved by run.py.
# ==============================================================================

import os
import argparse
import numpy as np

from _common import load_config, ensure_repo_on_path, diffusion_length_mm

ensure_repo_on_path()
from weights import calculate_full_pairwise_weights, calculate_distance


def random_valid_layout(config, num_inputs, nhidden1, nhidden2=0):
    """Sample a random node layout that satisfies the min_distance constraint."""
    sp = config.SPATIAL_PARAMS
    xr, yr = sp['hidden_nodes_x_range'], sp['hidden_nodes_y_range']
    ox = sp['output_node_x_range'][0]
    oy = sp['output_node_y_range'][0]
    md = sp['min_distance']
    n_nodes = num_inputs + nhidden1 + nhidden2
    for _ in range(200000):
        x = list(np.random.randint(*xr, n_nodes)) + [ox]
        y = list(np.random.randint(*yr, n_nodes)) + [oy]
        if calculate_distance(x, y, md):
            return np.array(x), np.array(y)
    raise RuntimeError("Could not sample a valid layout; relax min_distance.")


def pathway_mask(num_inputs, nhidden1, nhidden2, n_total):
    """
    Boolean (n_total x n_total) mask: True where (i<-j) is an ASSIGNED
    feed-forward connection used by the network.
    Node ordering: [inputs, hidden1, (hidden2), output].
    """
    mask = np.zeros((n_total, n_total), dtype=bool)
    i0 = 0
    in_idx = list(range(i0, num_inputs)); i0 += num_inputs
    h1_idx = list(range(i0, i0 + nhidden1)); i0 += nhidden1
    if nhidden2 > 0:
        h2_idx = list(range(i0, i0 + nhidden2)); i0 += nhidden2
    out_idx = [n_total - 1]

    def connect(src_list, dst_list):
        for s in src_list:
            for d in dst_list:
                mask[d, s] = True       # d receives from s

    connect(in_idx, h1_idx)
    if nhidden2 > 0:
        connect(h1_idx, h2_idx)
        connect(h2_idx, out_idx)
    else:
        connect(h1_idx, out_idx)
    return mask


def main():
    ap = argparse.ArgumentParser(description="SBANN crosstalk analysis")
    ap.add_argument('--module', default='logic', choices=['logic', 'binary', 'kirc'])
    ap.add_argument('--num-inputs', type=int, default=None,
                    help="override #inputs (default: 2 logic / 4 binary / 3 kirc)")
    ap.add_argument('--nhidden1', type=int, default=2)
    ap.add_argument('--nhidden2', type=int, default=2,
                    help="only used for kirc (2 hidden layers)")
    ap.add_argument('--positions-x', default=None)
    ap.add_argument('--positions-y', default=None)
    ap.add_argument('--positions', default=None,
                    help="single .npy holding [x_positions, y_positions] "
                         "(the logic module saves positions this way)")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='crosstalk')
    args = ap.parse_args()

    np.random.seed(args.seed)
    config = load_config(args.module)

    default_inputs = {'logic': 2, 'binary': 4, 'kirc': 3}[args.module]
    num_inputs = args.num_inputs or default_inputs
    nhidden2 = args.nhidden2 if args.module == 'kirc' else 0

    if args.positions:
        arr = np.load(args.positions, allow_pickle=True)
        x = np.asarray(arr[0], dtype=float)
        y = np.asarray(arr[1], dtype=float)
        n_total = len(x)
        nhidden1 = max(n_total - num_inputs - 1 - nhidden2, 1)
        print(f"Loaded layout with {n_total} colonies from {args.positions}.")
    elif args.positions_x and args.positions_y:
        x = np.asarray(np.load(args.positions_x, allow_pickle=True)).astype(float)
        y = np.asarray(np.load(args.positions_y, allow_pickle=True)).astype(float)
        # infer hidden sizes from total node count if possible
        n_total = len(x)
        nhidden = n_total - num_inputs - 1 - nhidden2
        nhidden1 = max(nhidden, 1)
        print(f"Loaded layout with {n_total} colonies from saved positions.")
    else:
        nhidden1 = args.nhidden1
        x, y = random_valid_layout(config, num_inputs, nhidden1, nhidden2)
        print("No saved positions given -> using a random VALID layout "
              "(for illustration; use optimised positions for a full run).")

    n_total = len(x)
    W = calculate_full_pairwise_weights(x, y, config)
    mask = pathway_mask(num_inputs, nhidden1, nhidden2, n_total)

    on_vals = W[mask]
    off_mask = (~mask) & (~np.eye(n_total, dtype=bool))
    off_vals = W[off_mask]

    def summ(v):
        v = np.asarray(v, dtype=float)
        return (v.mean(), np.median(v), v.min(), v.max())

    on_mean, on_med, on_min, on_max = summ(on_vals)
    off_mean, off_med, off_min, off_max = summ(off_vals)
    rho_mean = off_mean / on_mean if on_mean > 0 else float('inf')
    rho_med = off_med / on_med if on_med > 0 else float('inf')

    print("\n" + "=" * 70)
    print(f"CROSSTALK ANALYSIS  (module={args.module})")
    print("=" * 70)
    print(f"Diffusion length 2*sqrt(Dt) = {diffusion_length_mm(config):.2f} mm")
    print(f"Colonies: {n_total}  (inputs={num_inputs}, h1={nhidden1}, "
          f"h2={nhidden2}, output=1)")
    print(f"ON-pathway  connections: n={mask.sum():4d}  "
          f"mean={on_mean:.3e} median={on_med:.3e} "
          f"[{on_min:.3e}, {on_max:.3e}]")
    print(f"OFF-pathway couplings:   n={off_mask.sum():4d}  "
          f"mean={off_mean:.3e} median={off_med:.3e} "
          f"[{off_min:.3e}, {off_max:.3e}]")
    print(f"\nCrosstalk ratio  rho(mean)   = {rho_mean:.3f}")
    print(f"Crosstalk ratio  rho(median) = {rho_med:.3f}")
    print("  (rho << 1 means off-pathway diffusion is weak relative to the")
    print("   signalling connections, i.e. the assigned-connectivity model is")
    print("   a reasonable idealisation for this geometry.)")
    print("=" * 70 + "\n")

    # Save a heatmap of the full pairwise weight matrix
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        from plot_style import apply_pub_style, save_pub
        apply_pub_style()
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        im = ax.imshow(np.log10(W + 1e-300), cmap='viridis', aspect='equal')
        fig.colorbar(im, ax=ax, label='log10 diffusion weight')
        ax.set_title(f'All-pairs diffusion weights ({args.module})')
        ax.set_xlabel('source colony'); ax.set_ylabel('target colony')
        fig.tight_layout()
        save_pub(fig, f"{args.out}_{args.module}_Wmatrix", dpi=300)
        print(f"Saved heatmap: {args.out}_{args.module}_Wmatrix.png / .pdf")
    except Exception as e:
        print(f"(heatmap skipped: {e})")

    np.save(f"{args.out}_{args.module}_W.npy", W)
    with open(f"{args.out}_{args.module}_summary.txt", 'w') as f:
        f.write(f"module={args.module}\n")
        f.write(f"n_colonies={n_total}\n")
        f.write(f"on_pathway mean={on_mean:.6e} median={on_med:.6e}\n")
        f.write(f"off_pathway mean={off_mean:.6e} median={off_med:.6e}\n")
        f.write(f"rho_mean={rho_mean:.6f}\nrho_median={rho_med:.6f}\n")
    print(f"Saved summary: {args.out}_{args.module}_summary.txt")


if __name__ == '__main__':
    main()
