#!/usr/bin/env python3
"""Logic-gate panels (Fig 1 NAND + S1-S3) as individual figures, from saved outputs."""
import os, glob, argparse, numpy as np, sbann_figs as F
from _plotcommon import load_config

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='../1_logic_gates_2_inputs')
    ap.add_argument('--out', default='figures')
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    cfg = load_config(args.dir); ss = cfg.SPATIAL_PARAMS['spatial_scale']
    base = cfg.OUTPUT_PARAMS['base_filename']
    thr = cfg.DATA_PARAMS.get('input_threshold', 1e-8)

    all_top = {}
    for f in glob.glob(os.path.join(args.dir, f'{base}_top_solutions_*.npy')):
        d = np.load(f, allow_pickle=True).item()
        if isinstance(d, dict):
            all_top.update(d)

    for df in sorted(glob.glob(os.path.join(args.dir, f'{base}_data_*.npy'))):
        g = os.path.basename(df).replace(f'{base}_data_', '').replace('.npy', '')
        data = np.load(df); X, des, pred = data[:, :2], data[:, 2], data[:, 3]
        tt = np.load(os.path.join(args.dir, f'{base}_truth_table_{g}.npy'), allow_pickle=True).item()
        inp = np.asarray(tt['inputs']); logout = np.asarray(tt['log10_outputs'])
        states = [f"{int(a > thr)}{int(b > thr)}" for a, b in inp]
        fold = float(logout.max() - logout.min())
        pos = np.load(os.path.join(args.dir, f'{base}_positions_{g}.npy'), allow_pickle=True)
        xp, yp = np.asarray(pos[0], float), np.asarray(pos[1], float)
        w = np.asarray(np.load(os.path.join(args.dir, f'{base}_weights_{g}.npy'), allow_pickle=True), float)
        sol0 = (all_top.get(g, [{}]) or [{}])[0]
        h1 = sol0.get('hidden1_topology') or ['HP'] * (len(xp) - 3)
        ot = str(sol0.get('output_topology', 'HP'))
        p = os.path.join(args.out, f'fig_logic_{g}')
        # one 2x2 composite per gate (A training, B predicted, C truth, D topology),
        # matching the manuscript layout; topology panel is grid-only (no x/y axis)
        F.logic_four_panel(X, des, pred, g, states, logout, fold,
                           xp, yp, 2, list(h1), ot, w, p, spatial_scale=ss)
        print('rendered 2x2 composite for', g)

if __name__ == '__main__':
    main()
