# ==============================================================================
# PLOT_PREDICTION.PY - quick standalone plot of a saved logic-gate run
# ==============================================================================
# Reads the saved data file from the last completed run of a gate and plots the
# predicted decision map. Standalone: needs only numpy + matplotlib, no project
# modules, so it can be run from anywhere the .npy files live.
#
# It reads  logic_gate_data_<GATE>.npy  (saved by run.py / run_xor.py):
#   columns = [X1, X2, Y_desired, Y_predicted], one row per test point.
#
# USAGE:
#   python plot_prediction.py                 # XOR, files in current folder
#   python plot_prediction.py --gate XNOR
#   python plot_prediction.py --dir . --gate XOR --both   # desired + predicted
# ==============================================================================

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')          # file output only; no display needed
import matplotlib.pyplot as plt


def apply_style():
    """Publication style: Arial, no top/right frame, outward ticks, editable PDF."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 16,
        'axes.labelsize': 18,
        'axes.titlesize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'axes.linewidth': 1.2,
        'pdf.fonttype': 42,        # editable text in Illustrator
        'ps.fonttype': 42,
        'savefig.bbox': 'tight',
        'savefig.dpi': 300,
    })


def scatter_panel(ax, x, y, z, cbar_label):
    sc = ax.scatter(x, y, c=z, cmap='viridis', s=18, edgecolors='none')
    ax.set_xlabel('log$_{10}$ input 1 (M)')
    ax.set_ylabel('log$_{10}$ input 2 (M)')
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    return sc


def main():
    ap = argparse.ArgumentParser(description='Plot prediction for a saved logic-gate run')
    ap.add_argument('--dir', default='.', help='folder with the .npy files (default: current)')
    ap.add_argument('--gate', default='XOR', help='gate name (default: XOR)')
    ap.add_argument('--out', default=None, help='output folder (default: same as --dir)')
    ap.add_argument('--both', action='store_true', help='also show the desired map beside it')
    args = ap.parse_args()

    out_dir = args.out or args.dir
    os.makedirs(out_dir, exist_ok=True)

    data_path = os.path.join(args.dir, f'logic_gate_data_{args.gate}.npy')
    if not os.path.isfile(data_path):
        raise SystemExit(f'File not found: {data_path}\n'
                         f'Run the gate first, or check --dir / --gate.')

    data = np.load(data_path)
    x = np.log10(data[:, 0])
    y = np.log10(data[:, 1])
    z_desired = np.log10(data[:, 2])
    z_pred = np.log10(data[:, 3])

    apply_style()

    if args.both:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
        scatter_panel(axes[0], x, y, z_desired, 'log$_{10}$ output')
        scatter_panel(axes[1], x, y, z_pred, 'log$_{10}$ output')
        fig.tight_layout()
    else:
        fig, ax = plt.subplots(figsize=(5.4, 4.4))
        scatter_panel(ax, x, y, z_pred, 'log$_{10}$ output')
        fig.tight_layout()

    stem = os.path.join(out_dir, f'prediction_{args.gate}')
    fig.savefig(stem + '.png')
    fig.savefig(stem + '.pdf')
    plt.close(fig)

    # quick numeric readout from the truth-table file, if present
    tt_path = os.path.join(args.dir, f'logic_gate_truth_table_{args.gate}.npy')
    if os.path.isfile(tt_path):
        tt = np.load(tt_path, allow_pickle=True).item()
        logs = np.asarray(tt['log10_outputs'])   # order [00, 10, 01, 11]
        if args.gate.upper() == 'XOR':
            on, off = [1, 2], [0, 3]
        else:
            on, off = [0, 3], [1, 2]
        on_lvl = min(logs[i] for i in on)
        off_lvl = max(logs[i] for i in off)
        print(f'Truth table log10 [00,10,01,11] = '
              f'{[round(float(v), 2) for v in logs]}')
        print(f'ON ~ {on_lvl:.2f}, OFF ~ {off_lvl:.2f}, '
              f'worst-case fold-change ~ 10^{on_lvl - off_lvl:.2f}')

    print(f'Saved: {stem}.png and {stem}.pdf')


if __name__ == '__main__':
    main()
