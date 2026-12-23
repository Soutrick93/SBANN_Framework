#!/usr/bin/env python3
"""KIRC disease-classifier panels (Fig 3) as individual figures, from saved outputs."""
import os, argparse, numpy as np, sbann_figs as F
from _plotcommon import load_config
from sklearn.metrics import confusion_matrix

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='../3_disease_classifier')
    ap.add_argument('--out', default='figures')
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    cfg = load_config(args.dir); ss = cfg.SPATIAL_PARAMS['spatial_scale']
    base = cfg.OUTPUT_PARAMS['base_filename']
    rmin = cfg.NN_PARAMS['rescale_min']; rmax = cfg.NN_PARAMS['rescale_max']
    feats = cfg.DATA_PARAMS['features']

    tr = np.load(os.path.join(args.dir, f'{base}_train_output_data.npy'))
    te = np.load(os.path.join(args.dir, f'{base}_test_output_data.npy'))
    alld = np.vstack([tr, te])
    X = alld[:, :3]; ytrue = alld[:, 3].astype(int); ypred = alld[:, 4].astype(int)
    Xn = np.clip((X - rmin) / (rmax - rmin), 0, 1)
    cm = confusion_matrix(te[:, 3].astype(int), te[:, 4].astype(int), labels=[0, 1])
    act = [float(v) for v in np.load(os.path.join(args.dir, f'{base}_act_func_params.npy'), allow_pickle=True)]
    KH, nH, KL, nL = act[:4]
    xp = np.asarray(np.load(os.path.join(args.dir, f'{base}_x_positions.npy'), allow_pickle=True), float)
    yp = np.asarray(np.load(os.path.join(args.dir, f'{base}_y_positions.npy'), allow_pickle=True), float)
    w = np.asarray(np.load(os.path.join(args.dir, f'{base}_weights.npy'), allow_pickle=True), float)
    h1 = list(np.load(os.path.join(args.dir, f'{base}_hidden1_topology.npy'), allow_pickle=True))
    h2 = list(np.load(os.path.join(args.dir, f'{base}_hidden2_topology.npy'), allow_pickle=True))
    ot = str(np.load(os.path.join(args.dir, f'{base}_output_topology.npy'), allow_pickle=True))
    p = os.path.join(args.out, 'fig_kirc')
    # one 6-panel composite (A truth, B predicted, C correct, D confusion,
    # E activations, F topology), matching the manuscript Figure 3 layout
    F.kirc_composite(Xn, ytrue, ypred, feats, cm, KH, nH, KL, nL, (rmin, rmax),
                     xp, yp, 3, [h1, h2], ot, w, p)
    print('rendered KIRC 6-panel composite')

if __name__ == '__main__':
    main()
