# SBANN: Spatial Bacterial Artificial Neural Networks

Code for the paper *Designing spatial neuromorphic computation across engineered
bacterial communities*.

An SBANN treats engineered microbial colonies on an agar surface as the units of
a feed-forward neural network. Network weights are encoded by the spatial
positions of the colonies: the coupling between two colonies is a diffusion
attenuation factor

```
w = erfc( dx / (2*sqrt(D*t)) ) * erfc( dy / (2*sqrt(D*t)) )
```

and nonlinear activation is provided by high-pass (HP) and low-pass (LP)
quorum-sensing response functions. A genetic algorithm jointly optimises the
colony layout, the network topology and, where enabled, the activation
parameters.

## Repository layout

```
GA.py                         Genetic-algorithm optimiser
mlp.py                        Forward model (activation + inter-layer rescaling)
weights.py                    Diffusion weights from colony positions
loss.py                       RMSLE loss
plot_style.py                 Shared plotting style

1_logic_gates_2_inputs/       Module 1: two-input logic gates (OR, NOR, AND, NAND; XOR/XNOR add-on)
2_binary_classifier_4_inputs/ Module 2: four-input classifiers (Prime, Parity, Vowel, PerfectPower)
3_disease_classifier/         Module 3: KIRC miRNA disease classifier
analysis/                     Validation scripts (cross-validation, noise, reproducibility,
                              time sensitivity, crosstalk, 2-D diffusion check)
SBANN_plots/                  Publication-figure scripts
```

Each module has its own `config.py` (diffusion geometry, operating window, GA
settings), a `data_generator.py` or data file, and a `run.py`.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.9+ with numpy, scipy, pandas, matplotlib and scikit-learn.

## Usage

The genetic algorithm is compute-heavy and is meant to be run locally. Each
`run.py` has a command-line interface.

```bash
# Module 1 - logic gates
cd 1_logic_gates_2_inputs && python run.py --all
#   XOR / XNOR add-on:
python run_xor.py --all

# Module 2 - binary classifiers (Prime = primality, Parity = odd/even)
cd ../2_binary_classifier_4_inputs && python run.py --operations Prime Parity Vowel PerfectPower

# Module 3 - KIRC classifier (place KIRC_Data.csv in this folder first)
cd ../3_disease_classifier && python run.py --run
#   To exercise the pipeline without the real data, generate a synthetic file:
#   python make_synthetic_kirc.py --out KIRC_Data.csv

# Validation scripts
cd ../analysis && python kfold_crossval_kirc.py --csv ../3_disease_classifier/KIRC_Data.csv --folds 5
```

The analysis scripts take small defaults for a quick check. Increase
`--npop`, `--ngen`, `--reps` and `--folds` for a full run.

## Model parameters

The diffusion geometry and operating window are set in each module's `config.py`:
D = 5e-10 m^2/s, t = 3.2e4 s (~9 h), spatial scale 1e-4 m/unit (1 unit = 0.1 mm),
minimum colony separation 2.5 mm, and an operating concentration window of
1e-10 to 1e-6 M for inputs and inter-layer signals.

Design rule: choose D, t and the colony spacings so that the smallest spacing
gives a diffusion-length ratio `z` above ~0.3 (weight not saturated) and the
largest gives `z` below ~2.5 (weight above the erfc floor). Keep all inputs and
inter-layer signals in the operating window and place the Hill `K` inside it.

## Figures

`SBANN_plots/` rebuilds the manuscript figures from the `.npy` files that each
`run.py` saves. See `SBANN_plots/README_PLOTS.md` for details.

## Data

Module 3 uses TCGA-KIRC miRNA expression (features `miR-200c`, `miR-204`,
`miR-887`, with a `Status` label). `make_synthetic_kirc.py` generates a synthetic
stand-in for pipeline testing only; it should not be used for reported results.

## Citation

If you use this code, please cite the paper (*Designing spatial neuromorphic
computation across engineered bacterial communities*).
