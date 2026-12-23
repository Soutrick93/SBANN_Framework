# ==============================================================================
# MAKE_SYNTHETIC_KIRC.PY  -  smoke-test data ONLY
# ==============================================================================
# Generates a small synthetic KIRC_Data.csv with the same columns and the same
# shape as the real cohort, so the pipeline and the analysis scripts can be
# exercised WITHOUT the real patient data. A real KIRC_Data.csv (a TCGA
# miRNA table) should replace this for any reported result.
#
#   columns: miR-200c, miR-204, miR-887, Status ('Healthy' / 'KIRC')
#
# Usage:  python make_synthetic_kirc.py --n 120 --out KIRC_Data_synthetic.csv
# ==============================================================================

import argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='KIRC_Data_synthetic.csv')
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    n_h = args.n // 2
    n_k = args.n - n_h

    # Healthy vs KIRC separated in expression (positive values, log-normal-ish)
    def draw(mean, sd, n):
        return 10 ** rng.normal(mean, sd, n)

    miR200c = np.concatenate([draw(3.0, 0.3, n_h), draw(2.4, 0.3, n_k)])
    miR204 = np.concatenate([draw(2.5, 0.3, n_h), draw(3.1, 0.3, n_k)])
    miR887 = np.concatenate([draw(2.0, 0.3, n_h), draw(2.6, 0.3, n_k)])
    status = np.array(['Healthy'] * n_h + ['KIRC'] * n_k)

    df = pd.DataFrame({
        'miR-200c': miR200c,
        'miR-204': miR204,
        'miR-887': miR887,
        'Status': status,
    }).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {df.shape}, "
          f"KIRC={int((status=='KIRC').sum())}, Healthy={int((status=='Healthy').sum())}")


if __name__ == '__main__':
    main()
