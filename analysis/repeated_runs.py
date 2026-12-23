# ==============================================================================
# REPEATED_RUNS.PY
# ==============================================================================
# The genetic algorithm is stochastic, so a single run is not evidence of a
# robust solution. This script runs the GA N times with different seeds on the
# same task and reports the distribution of the best fitness (RMSLE) and, for
# the classifier tasks, the training-set label accuracy.
#
# Use a small --npop/--ngen for a quick check and scale up for a full run.
# With the `seed` argument each run is individually reproducible.
#
# Usage:
#   python repeated_runs.py --module logic  --which AND   --runs 10
#   python repeated_runs.py --module binary --which Prime --runs 10
#   python repeated_runs.py --module kirc --runs 10 --npop 3000 --ngen 10
# ==============================================================================

import argparse
import numpy as np

from _common import load_config, build_data, ensure_repo_on_path

ensure_repo_on_path()
from GA import run_genetic_algorithm
from mlp import MLP
from loss import loss_fn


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
    ap = argparse.ArgumentParser(description="Repeated GA runs (stochasticity)")
    ap.add_argument('--module', default='logic', choices=['logic', 'binary', 'kirc'])
    ap.add_argument('--which', default=None, help="gate (logic) or operation (binary)")
    ap.add_argument('--runs', type=int, default=10)
    ap.add_argument('--npop', type=int, default=None)
    ap.add_argument('--ngen', type=int, default=None)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='repeated_runs')
    args = ap.parse_args()

    config = load_config(args.module)
    if args.npop:
        config.GA_PARAMS['npop'] = args.npop
    if args.ngen:
        config.GA_PARAMS['ngen'] = args.ngen

    X, Y, num_inputs, hidden_sizes, task = build_data(
        args.module, config, which=args.which, csv_file=args.csv)

    fits, accs = [], []
    for k in range(args.runs):
        res = run_genetic_algorithm(X, Y, len(X), config, num_inputs,
                                    verbose=False, seed=args.seed + k)
        w, h1, h2, out_t, act, xp, yp, tops = res
        hs = [len(h1)] if h2 is None else [len(h1), len(h2)]
        net = MLP(num_inputs, h1 if h2 is None else [h1, h2], out_t, config, act)
        yhat = predict(net, w, X, num_inputs, hs)
        fit = loss_fn(X, Y, w, net, len(X), num_inputs, hs)
        acc = label_accuracy(yhat, Y, task)
        fits.append(fit); accs.append(acc)
        print(f"  run {k+1:2d}/{args.runs}: RMSLE={fit:.4f}  train_acc={acc*100:5.1f}%")

    fits = np.array(fits); accs = np.array(accs)
    print("\n" + "=" * 60)
    print(f"REPEATED RUNS  (module={args.module}, which={args.which}, N={args.runs})")
    print("=" * 60)
    print(f"RMSLE      : {fits.mean():.4f} +/- {fits.std():.4f}  "
          f"[min {fits.min():.4f}, max {fits.max():.4f}]")
    print(f"Train acc  : {accs.mean()*100:.1f}% +/- {accs.std()*100:.1f}%  "
          f"[min {accs.min()*100:.1f}%, max {accs.max()*100:.1f}%]")
    print("=" * 60)

    np.savetxt(f"{args.out}_{args.module}.csv",
               np.column_stack([fits, accs]),
               delimiter=",", header="rmsle,train_accuracy", comments="")
    print(f"Saved: {args.out}_{args.module}.csv")


if __name__ == '__main__':
    main()
