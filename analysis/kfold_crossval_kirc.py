# ==============================================================================
# KFOLD_CROSSVAL_KIRC.PY
# ==============================================================================
# A single train/test split on a small miRNA cohort is not enough evidence for
# a disease-classification claim. This script provides:
#
#   * STRATIFIED k-FOLD cross-validation of the SBANN (Module 3) classifier,
#     reporting AUROC, sensitivity (recall of KIRC), specificity, balanced
#     accuracy and F1 as mean +/- std across folds.
#   * A LOGISTIC-REGRESSION baseline on the same folds, so the SBANN result can
#     be read against a standard linear classifier.
#   * A RANDOM-PLACEMENT control: networks with random (unoptimised) colony
#     layouts/topologies, to show the genetic optimisation actually contributes
#     skill beyond a random spatial arrangement.
#
# The SBANN per fold is trained with the common GA; because that is expensive,
# the GA size here is small by default and fully configurable. Increase
# --npop / --ngen for a publication-quality run.
#
# Usage:
#   python kfold_crossval_kirc.py --csv ../3_disease_classifier/KIRC_Data.csv \
#          --folds 5 --npop 3000 --ngen 10 --seed 42
# ==============================================================================

import os
import argparse
import numpy as np
import pandas as pd

from _common import load_config, ensure_repo_on_path

ensure_repo_on_path()
from GA import run_genetic_algorithm
from mlp import MLP

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, recall_score, f1_score,
                             balanced_accuracy_score, confusion_matrix)


def load_kirc(csv_file, config):
    """Replicate Module 3 preprocessing: log10 -> min-max -> operating window."""
    df = pd.read_csv(csv_file)
    feats = config.DATA_PARAMS['features']
    c = 1
    cols = []
    for f in feats:
        raw = df[f].values.astype(float)
        lg = np.log10(raw - np.min(raw) + c)
        nm = (lg - np.min(lg)) / (np.max(lg) - np.min(lg))
        cols.append(nm)
    Xn = np.stack(cols, axis=1)                       # normalised [0,1]
    rmin = config.NN_PARAMS['rescale_min']
    rmax = config.NN_PARAMS['rescale_max']
    X = Xn * (rmax - rmin) + rmin                      # mapped into AHL window
    Y = (df[config.DATA_PARAMS['target']].str.lower() != 'healthy').astype(int).values
    return X, Xn, Y


def sbann_predict(network, weights, X, num_inputs, nHN1, nHN2):
    weights = np.array(weights)
    wH1 = weights[0:num_inputs * nHN1].reshape(nHN1, num_inputs)
    wH2 = weights[num_inputs * nHN1:num_inputs * nHN1 + nHN1 * nHN2].reshape(nHN2, nHN1)
    wO = weights[num_inputs * nHN1 + nHN1 * nHN2:]
    out = np.array([network.forward(X[i, :], wH1, wH2, wO) for i in range(len(X))])
    return out


def metrics(y_true, y_score, threshold=0.5):
    y_pred = (y_score > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    try:
        auroc = roc_auc_score(y_true, y_score)
    except ValueError:
        auroc = float('nan')
    return {
        'AUROC': auroc,
        'Sensitivity': sens,
        'Specificity': spec,
        'BalancedAcc': balanced_accuracy_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred, zero_division=0),
    }


def summarise(name, fold_metrics):
    keys = ['AUROC', 'Sensitivity', 'Specificity', 'BalancedAcc', 'F1']
    print(f"\n{name}")
    print("-" * 60)
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        vals = vals[~np.isnan(vals)]
        out[k] = (vals.mean(), vals.std())
        print(f"  {k:<13}: {vals.mean():.3f} +/- {vals.std():.3f}")
    return out


def main():
    ap = argparse.ArgumentParser(description="KIRC k-fold CV with baselines")
    ap.add_argument('--csv', default='../3_disease_classifier/KIRC_Data.csv')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--npop', type=int, default=3000)
    ap.add_argument('--ngen', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='kirc_cv')
    args = ap.parse_args()

    config = load_config('kirc')
    config.GA_PARAMS['npop'] = args.npop
    config.GA_PARAMS['ngen'] = args.ngen

    if not os.path.exists(args.csv):
        raise FileNotFoundError(
            f"KIRC data not found at {args.csv}. Point --csv at a KIRC_Data.csv.")

    X, Xn, Y = load_kirc(args.csv, config)
    num_inputs = X.shape[1]
    print(f"Loaded {len(Y)} samples; KIRC={int(Y.sum())}, Healthy={int((Y==0).sum())}")
    print(f"GA per fold: npop={args.npop}, ngen={args.ngen}, folds={args.folds}")

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    sbann_m, logit_m, random_m = [], [], []

    for fold, (tr, te) in enumerate(skf.split(X, Y), 1):
        print(f"\n===== Fold {fold}/{args.folds} =====")
        Xtr, Xte, Ytr, Yte = X[tr], X[te], Y[tr], Y[te]

        # ---- SBANN (GA-optimised) ----
        res = run_genetic_algorithm(Xtr, Ytr, len(Xtr), config, num_inputs,
                                    verbose=False, seed=args.seed + fold)
        (w, h1, h2, out_t, act, xp, yp, _tops) = res
        net = MLP(num_inputs, [h1, h2], out_t, config, act)
        score = sbann_predict(net, w, Xte, num_inputs, len(h1), len(h2))
        sbann_m.append(metrics(Yte, score))
        print(f"  SBANN   AUROC={sbann_m[-1]['AUROC']:.3f} "
              f"BalAcc={sbann_m[-1]['BalancedAcc']:.3f}")

        # ---- Logistic-regression baseline (on normalised features) ----
        sc = StandardScaler().fit(Xn[tr])
        lr = LogisticRegression(max_iter=1000).fit(sc.transform(Xn[tr]), Ytr)
        lscore = lr.predict_proba(sc.transform(Xn[te]))[:, 1]
        logit_m.append(metrics(Yte, lscore))
        print(f"  Logit   AUROC={logit_m[-1]['AUROC']:.3f} "
              f"BalAcc={logit_m[-1]['BalancedAcc']:.3f}")

        # ---- Random-placement control (no GA; best of a few random nets) ----
        best = None
        rng = np.random.RandomState(args.seed * 100 + fold)
        for _ in range(20):
            cfg2 = config  # same spatial params
            # one random individual via a 1-generation, tiny-population GA call
            cfg2.GA_PARAMS['npop'] = 50
            cfg2.GA_PARAMS['ngen'] = 1
            r = run_genetic_algorithm(Xtr, Ytr, len(Xtr), cfg2, num_inputs,
                                      verbose=False, seed=int(rng.randint(1e9)))
            (rw, rh1, rh2, rout, ract, _x, _y, _t) = r
            rnet = MLP(num_inputs, [rh1, rh2], rout, cfg2, ract)
            rsc = sbann_predict(rnet, rw, Xte, num_inputs, len(rh1), len(rh2))
            m = metrics(Yte, rsc)
            if best is None or (not np.isnan(m['AUROC']) and m['AUROC'] > best['AUROC']):
                best = m
        random_m.append(best)
        # restore GA size for next fold's SBANN run
        config.GA_PARAMS['npop'] = args.npop
        config.GA_PARAMS['ngen'] = args.ngen
        print(f"  Random  AUROC={best['AUROC']:.3f} BalAcc={best['BalancedAcc']:.3f}")

    print("\n" + "=" * 70)
    print(f"CROSS-VALIDATED RESULTS  ({args.folds}-fold, stratified)")
    print("=" * 70)
    s = summarise("SBANN (GA-optimised)", sbann_m)
    l = summarise("Logistic regression (baseline)", logit_m)
    r = summarise("Random placement (control)", random_m)

    # Save a small CSV table
    import csv
    with open(f"{args.out}_summary.csv", 'w', newline='') as f:
        wtr = csv.writer(f)
        wtr.writerow(['method', 'metric', 'mean', 'std'])
        for name, d in [('SBANN', s), ('Logistic', l), ('Random', r)]:
            for k, (mu, sd) in d.items():
                wtr.writerow([name, k, f"{mu:.4f}", f"{sd:.4f}"])
    print(f"\nSaved: {args.out}_summary.csv")


if __name__ == '__main__':
    main()
