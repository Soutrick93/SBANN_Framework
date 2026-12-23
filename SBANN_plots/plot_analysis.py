#!/usr/bin/env python3
"""Render the new-analysis figures. The four robustness/validation panels are
combined into ONE figure (fig_analysis); the crosstalk matrix is separate."""
import os, argparse, sbann_figs as F

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis-dir', default='../analysis')
    ap.add_argument('--out', default='figures')
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    d = args.analysis_dir; o = args.out

    F.fig_analysis_composite(
        os.path.join(d, 'time_sensitivity_logic.csv'),
        os.path.join(d, 'noise_robustness_logic.csv'),
        os.path.join(d, 'repeated_runs_logic.csv'),
        os.path.join(d, 'kirc_cv_summary.csv'),
        os.path.join(o, 'fig_analysis'))
    print('rendered fig_analysis (A time, B noise, C reproducibility, D KIRC CV)')

    xt = os.path.join(d, 'crosstalk_logic_W.npy')
    if os.path.exists(xt):
        F.fig_crosstalk(xt, os.path.join(o, 'fig_crosstalk')); print('rendered fig_crosstalk')
    else:
        print('skip crosstalk (crosstalk_logic_W.npy not found)')

if __name__ == '__main__':
    main()
