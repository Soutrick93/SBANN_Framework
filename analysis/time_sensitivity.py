# ==============================================================================
# TIME_SENSITIVITY.PY
# ==============================================================================
# The diffusion weight depends on the assay time t only through the diffusion
# length L = 2*sqrt(D t). This script sweeps t over a realistic range for a
# FIXED colony layout and reports how the connection weights shift, showing
# (a) that t ~ 9 h sits on a well-behaved part of the curve, and (b) how
# sensitive the weights are to the choice of t.
#
# It operates on geometry alone (no training needed): for each t it recomputes
# 2*sqrt(Dt) and the assigned-pathway weights for a representative layout, and
# tabulates the min / median / max weight and the dynamic range.
#
# Usage:
#   python time_sensitivity.py --module logic
#   python time_sensitivity.py --module kirc --t-hours 1 2 4 9 24 72 279
# ==============================================================================

import argparse
import numpy as np

from _common import load_config, ensure_repo_on_path

ensure_repo_on_path()
from weights import calculate_weights_from_positions, calculate_distance


def random_valid_layout(config, num_inputs, hidden_sizes):
    sp = config.SPATIAL_PARAMS
    xr, yr = sp['hidden_nodes_x_range'], sp['hidden_nodes_y_range']
    ox, oy = sp['output_node_x_range'][0], sp['output_node_y_range'][0]
    md = sp['min_distance']
    n_nodes = num_inputs + sum(hidden_sizes)
    for _ in range(200000):
        x = list(np.random.randint(*xr, n_nodes)) + [ox]
        y = list(np.random.randint(*yr, n_nodes)) + [oy]
        if calculate_distance(x, y, md):
            return x, y
    raise RuntimeError("Could not sample a valid layout.")


def main():
    ap = argparse.ArgumentParser(description="SBANN time / diffusion-length sensitivity")
    ap.add_argument('--module', default='logic', choices=['logic', 'binary', 'kirc'])
    ap.add_argument('--t-hours', type=float, nargs='+',
                    default=[1, 2, 4, 9, 24, 72, 279],
                    help="assay times to test, in hours (279 h ~ original 1e6 s)")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='time_sensitivity')
    args = ap.parse_args()

    np.random.seed(args.seed)
    config = load_config(args.module)
    D = config.SPATIAL_PARAMS['diff_coefficient']

    num_inputs = {'logic': 2, 'binary': 4, 'kirc': 3}[args.module]
    hidden_sizes = [2, 2] if args.module == 'kirc' else [2]

    x, y = random_valid_layout(config, num_inputs, hidden_sizes)

    print("\n" + "=" * 78)
    print(f"TIME / DIFFUSION-LENGTH SENSITIVITY  (module={args.module}, "
          f"D={D} m^2/s)")
    print("=" * 78)
    print(f"{'t (h)':>8} {'t (s)':>12} {'2sqrt(Dt) mm':>14} "
          f"{'w_min':>10} {'w_med':>10} {'w_max':>10} {'range(dec)':>11}")
    print("-" * 78)

    rows = []
    for th in args.t_hours:
        t = th * 3600.0
        config.SPATIAL_PARAMS['time_step'] = t     # temporarily override
        L = 2.0 * (D * t) ** 0.5
        w = calculate_weights_from_positions(x, y, num_inputs, hidden_sizes, config)
        w = np.asarray(w, dtype=float)
        wpos = w[w > 0]
        wmin, wmed, wmax = wpos.min(), np.median(wpos), wpos.max()
        dyn = np.log10(wmax / wmin) if wmin > 0 else float('inf')
        print(f"{th:8.1f} {t:12.0f} {L*1e3:14.2f} "
              f"{wmin:10.2e} {wmed:10.2e} {wmax:10.2e} {dyn:11.2f}")
        rows.append((th, t, L * 1e3, wmin, wmed, wmax, dyn))

    print("=" * 78)
    print("Interpretation: a usable analog weight needs a wide, graded dynamic")
    print("range (several decades) WITHOUT collapsing to the erfc numerical")
    print("floor. Very large t (e.g. 279 h ~ original 1e6 s) over-diffuses and")
    print("flattens/collapses the weights; this t keeps them graded.\n")

    header = "t_hours,t_seconds,diff_len_mm,w_min,w_median,w_max,dynamic_range_decades"
    np.savetxt(f"{args.out}_{args.module}.csv", np.array(rows),
               delimiter=",", header=header, comments="")
    print(f"Saved: {args.out}_{args.module}.csv")


if __name__ == '__main__':
    main()
