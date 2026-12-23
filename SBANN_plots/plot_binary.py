#!/usr/bin/env python3
"""Multi-input classifier panels (Fig 2 + S4) as individual figures, from saved outputs."""
import os, glob, argparse, numpy as np, sbann_figs as F
from _plotcommon import load_config

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='../2_binary_classifier_4_inputs')
    ap.add_argument('--out', default='figures')
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    cfg = load_config(args.dir); ss = cfg.SPATIAL_PARAMS['spatial_scale']
    base = cfg.OUTPUT_PARAMS['base_filename']

    for df in sorted(glob.glob(os.path.join(args.dir, f'{base}_output_data_*.npy'))):
        op = os.path.basename(df).replace(f'{base}_output_data_', '').replace('.npy', '')
        data = np.load(df); ints = data[:, 0].astype(int); des, pred = data[:, 1], data[:, 2]
        labels = ([chr(ord('A') + int(i)) for i in ints] if op.lower() == 'vowel'
                  else [str(int(i)) for i in ints])
        xp = np.asarray(np.load(os.path.join(args.dir, f'{base}_x_positions_{op}.npy'), allow_pickle=True), float)
        yp = np.asarray(np.load(os.path.join(args.dir, f'{base}_y_positions_{op}.npy'), allow_pickle=True), float)
        w = np.asarray(np.load(os.path.join(args.dir, f'{base}_weights_{op}.npy'), allow_pickle=True), float)
        h1 = list(np.load(os.path.join(args.dir, f'{base}_hidden1_topology_{op}.npy'), allow_pickle=True))
        ot = str(np.load(os.path.join(args.dir, f'{base}_output_topology_{op}.npy'), allow_pickle=True))
        p = os.path.join(args.out, f'fig_binary_{op}')
        xlabel = 'letter' if op.lower() == 'vowel' else 'integer input'
        F.binary_composite(labels, des, pred, xp, yp, 4, list(h1), ot, w, p,
                           xlabel=xlabel)
        print('rendered composite for', op)

if __name__ == '__main__':
    main()
