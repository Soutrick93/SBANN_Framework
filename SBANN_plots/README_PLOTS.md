# SBANN publication figures (Python)

Rebuilds every manuscript figure in a consistent, Illustrator-editable style
(Arial, large fonts, minimal ticks, 2.5 mm topology grid, curved weight-scaled
edges). It reads the `.npy` files that `run.py` saves, so no re-run is
needed. Each panel is written as its OWN figure (A, B, C, ...) in both `.png`
and `.pdf`, so you can stitch them into the final layout in Illustrator.

## Install
    pip install numpy matplotlib pandas scikit-learn
(Arial is used if installed; otherwise it falls back to Helvetica/Nimbus/DejaVu.)

## Put this folder next to the module folders, then run
    cd plots
    python plot_logic.py    --dir ../1_logic_gates_2_inputs       --out figures
    python plot_binary.py   --dir ../2_binary_classifier_4_inputs --out figures
    python plot_kirc.py     --dir ../3_disease_classifier         --out figures
    python plot_analysis.py --analysis-dir ../analysis            --out figures

All panels land in `plots/figures/` as `.png` + `.pdf`.

## Panels produced
- Logic (per gate, e.g. NAND -> Fig 1; AND/OR/NOR -> S1-S3):
  one 2x2 composite per gate, `fig_logic_<gate>` (.png + .pdf), with
  A training, B predicted, C truth table (fold-change as an absolute number,
  e.g. ~3500), D topology (grid only, no x/y axis, curved weight-scaled arrows).
- Multi-input (Prime, Vowel -> Fig 2; PerfectPower -> S4):
  `fig_binary_<op>_A_bars`, `_B_topology`
- KIRC (Fig 3):
  `fig_kirc_A_truth`, `_B_predicted`, `_C_correct`, `_D_confusion`,
  `_E_activation`, `_F_topology`
- New analysis: one combined figure `fig_analysis` (A time-sensitivity,
  B noise, C reproducibility, D KIRC cross-validation), plus `fig_crosstalk`

## Customizing
- Colours: edit the `COL` dict at the top of `sbann_figs.py`.
- Fonts / tick sizes: `apply_style()` in `sbann_figs.py`.
- Topology: `draw_topology(...)` args — `r_node` (node size), `min_distance_mm`
  (keep-out halo + used for the grid), `grid_mm` (grid cell = 2.5 mm by default,
  labels every 5 mm). Input nodes are labelled I$_1$, I$_2$, ... (or the feature names for KIRC);
  the logic scatter axes use the same I$_1$/I$_2$ names. Each node carries a
  dashed keep-out ring (radius = min spacing) in its own colour. Scatter panels
  are dot clouds by default (fig_scatter style='region' for filled regions).

Notes
- Logic topology (HP/LP labels) is read from `*_top_solutions_*.npy`; if that
  file is absent the nodes default to HP.
- KIRC 3-D scatter axes are the min-max-normalised features (0-1), recovered
  from the saved window-scaled inputs.
