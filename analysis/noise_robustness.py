# ==============================================================================
# NOISE_ROBUSTNESS.PY
# ==============================================================================
# Real colonies do not read AHL concentrations exactly: expression is noisy.
# This script trains one SBANN on a task, then evaluates how its label accuracy
# degrades as multiplicative log-normal noise of increasing width is added to
# the inputs at test time. The output is an accuracy-vs-noise curve (and CSV),
# which characterises robustness to input noise.
#
# Noise model: x_noisy = x * 10**(N(0, sigma)), i.e. sigma is the noise width
# in DECADES (log10). sigma=0 is noiseless; sigma=0.3 is ~2x multiplicative sd.
#
# Usage:
#   python noise_robustness.py --module logic  --which AND
#   python noise_robustness.py --module binary --which Prime
#   python noise_robustness.py --module kirc --npop 3000 --ngen 10
# ==============================================================================

import argparse
import numpy as np

from _common import load_config, build_data, ensure_repo_on_path

ensure_repo_on_path()
from GA import run_genetic_algorithm
from mlp import MLP
from plot_style import apply_pub_style, save_pub


def predict(net, w, X, num_inputs, hidden_sizes):
    w = np.array(w)
    if len(hidden_sizes) == 1:
        nH1 = hidden_sizes[0]
        wH1 = w[0:num_inputs * nH1].reshape(nH1, num_inputs)
        wO = w[num_inputs * nH1:]
        return np.array([net.forward(X[i, :], wH1, wO) for i in range(len(X))])
    nH1, nH2 = hidden_sizes
    wH1 = w[0:num_inputs * nH1].reshape(nH1, num_inputs)
    wH2 = w[num_inputs * nH1:num_inputs * nH1 + nH1 * nH2].reshape(nH2, nH1)
    wO = w[num_inputs * nH1 + nH1 * nH2:]
    return np.array([net.forward(X[i, :], wH1, wH2, wO) for i in range(len(X))])


def label_accuracy(yhat, Y, task):
    if task['kind'] == 'kirc':
        return np.mean((yhat > task['thr']).astype(int) == Y)
    pred_on = np.log10(np.clip(yhat, 1e-300, None)) > task['thr']
    true_on = np.log10(np.clip(Y, 1e-300, None)) > task['thr']
    return np.mean(pred_on == true_on)


def main():
    ap = argparse.ArgumentParser(description="Input-noise robustness curve")
    ap.add_argument('--module', default='logic', choices=['logic', 'binary', 'kirc'])
    ap.add_argument('--which', default=None)
    ap.add_argument('--sigmas', type=float, nargs='+',
                    default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
                    help="noise widths in decades (log10)")
    ap.add_argument('--reps', type=int, default=20, help="noisy trials per sigma")
    ap.add_argument('--npop', type=int, default=None)
    ap.add_argument('--ngen', type=int, default=None)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='noise_robustness')
    args = ap.parse_args()

    config = load_config(args.module)
    if args.npop:
        config.GA_PARAMS['npop'] = args.npop
    if args.ngen:
        config.GA_PARAMS['ngen'] = args.ngen

    X, Y, num_inputs, hidden_sizes, task = build_data(
        args.module, config, which=args.which, csv_file=args.csv)

    # Train once (clean data)
    res = run_genetic_algorithm(X, Y, len(X), config, num_inputs,
                                verbose=False, seed=args.seed)
    w, h1, h2, out_t, act, xp, yp, tops = res
    hs = [len(h1)] if h2 is None else [len(h1), len(h2)]
    net = MLP(num_inputs, h1 if h2 is None else [h1, h2], out_t, config, act)

    rng = np.random.RandomState(args.seed + 999)
    print("\n" + "=" * 60)
    print(f"NOISE ROBUSTNESS  (module={args.module}, which={args.which})")
    print("=" * 60)
    print(f"{'sigma(dec)':>11} {'acc mean':>10} {'acc std':>9}")
    rows = []
    for sigma in args.sigmas:
        accs = []
        for _ in range(args.reps):
            if sigma > 0:
                Xn = X * 10 ** rng.normal(0.0, sigma, X.shape)
            else:
                Xn = X
            yhat = predict(net, w, Xn, num_inputs, hs)
            accs.append(label_accuracy(yhat, Y, task))
        accs = np.array(accs)
        print(f"{sigma:11.2f} {accs.mean()*100:9.1f}% {accs.std()*100:8.1f}%")
        rows.append((sigma, accs.mean(), accs.std()))
    print("=" * 60)

    np.savetxt(f"{args.out}_{args.module}.csv", np.array(rows),
               delimiter=",", header="sigma_decades,acc_mean,acc_std", comments="")
    print(f"Saved: {args.out}_{args.module}.csv")

    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        apply_pub_style()
        r = np.array(rows)
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        ax.errorbar(r[:, 0], r[:, 1] * 100, yerr=r[:, 2] * 100,
                    marker='o', capsize=3, color='#0072B2', lw=2)
        ax.set_xlabel('input noise width (decades, log10)')
        ax.set_ylabel('label accuracy (%)')
        ax.set_title(f'Noise robustness: {args.module} {args.which or ""}')
        ax.set_ylim([0, 105])
        fig.tight_layout()
        save_pub(fig, f"{args.out}_{args.module}", dpi=300)
        print(f"Saved: {args.out}_{args.module}.png / .pdf")
    except Exception as e:
        print(f"(plot skipped: {e})")


if __name__ == '__main__':
    main()
