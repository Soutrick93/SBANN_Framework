# ==============================================================================
# SBANN_FIGS.PY - publication figure toolkit (Python, MATLAB-quality)
# ==============================================================================
# Rebuilds the manuscript figures in a cohesive, editable style:
#   * logic 4-panel (training scatter, predicted scatter, truth-table bars,
#     spatial topology)
#   * grouped Desired/Predicted bars (multi-input classifiers)
#   * spatial topology graph (curved, weight-scaled, colour-coded edges)
#   * HP/LP activation curves with shaded operating window
#   * confusion-matrix heatmap, 3-D miRNA scatter
# Every figure saves as .png (preview) and .pdf (vector, editable in Illustrator).
# ==============================================================================

import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D  # noqa

# ------------------------------------------------------------------ palette
COL = {
    'on':      '#E2792B',   # warm orange  (ON / high / predicted)
    'off':     '#2F7FA6',   # cool blue    (OFF / low / desired)
    'correct': '#2BA06A',   # green
    'wrong':   '#C0392B',   # red
    'input':   '#7E4FA1',   # purple
    'hidden1': '#F0A63C',   # amber
    'hidden2': '#CC79A7',   # magenta
    'output':  '#2BA06A',   # green
    'edge_in': '#7E4FA1',
    'edge_h':  '#F0A63C',
    'edge_out':'#2BA06A',
    'grid':    '#D9D9D9',
}
# orange(low) -> blue(high) continuous map, echoing the MATLAB scatters
CMAP = LinearSegmentedColormap.from_list('sbann', ['#E2792B', '#F3D9B1', '#2F7FA6'])

# ---- uniform font sizes across every figure ----
AXIS_LABEL      = 22   # x/y axis titles
TICK_LABEL      = 18   # axis tick numbers
PANEL_LABEL     = 20   # A/B/C/D panel letters
LEGEND_SIZE     = 16   # legends
ANNOT_SIZE      = 14   # in-plot annotations (fold-change, mean, chance, ~9 h)
BAR_VALUE       = 15   # numbers printed on bars
NODE_LABEL      = 12   # topology node glyphs (HP/LP/I1)
TOPO_TICK       = 16   # topology (mm) tick numbers
D3_LABEL        = 16   # 3D axis titles
D3_TICK         = 12   # 3D tick numbers
CBAR_LABEL_SIZE = 22   # colorbar labels (= AXIS_LABEL)


def _preferred_sans():
    """First available Arial-family font: real Arial where present (Windows),
    else Liberation Sans (its metric-compatible twin), else a sane fallback."""
    import matplotlib.font_manager as fm
    avail = {f.name for f in fm.fontManager.ttflist}
    for name in ['Arial', 'Liberation Sans', 'Helvetica', 'Nimbus Sans', 'DejaVu Sans']:
        if name in avail:
            return name
    return 'DejaVu Sans'


def apply_style():
    sans = _preferred_sans()
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        # Arial on machines that have it (e.g. Windows); Liberation Sans is the
        # metric-compatible Arial twin used as a universal fallback so the type
        # looks identical everywhere.
        'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica',
                            'Nimbus Sans', 'DejaVu Sans'],
        # render math text (X_1, log_10, ...) in the same Arial-family font as
        # the body, so every character on the figure matches.
        'mathtext.fontset': 'custom',
        'mathtext.rm': sans, 'mathtext.it': f'{sans}:italic',
        'mathtext.bf': f'{sans}:bold', 'mathtext.default': 'regular',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'axes.linewidth': 1.8, 'font.size': 18,
        'axes.labelsize': AXIS_LABEL, 'axes.titlesize': AXIS_LABEL,
        'xtick.labelsize': TICK_LABEL, 'ytick.labelsize': TICK_LABEL,
        'xtick.major.size': 10, 'ytick.major.size': 10,
        'xtick.major.width': 1.8, 'ytick.major.width': 1.8,
        # grey x/y axis lines and tick marks; labels stay dark for readability
        'axes.edgecolor': '#9A9A9A',
        'xtick.color': '#9A9A9A', 'ytick.color': '#9A9A9A',
        'xtick.labelcolor': '#222222', 'ytick.labelcolor': '#222222',
        'axes.labelcolor': '#222222',
        'legend.fontsize': LEGEND_SIZE, 'legend.frameon': False,
        'figure.dpi': 120, 'savefig.bbox': 'tight',
    })


def save(fig, path_no_ext, dpi=600):
    fig.savefig(path_no_ext + '.png', dpi=dpi)
    fig.savefig(path_no_ext + '.pdf')


def _fewer_ticks(ax, nx=5, ny=5):
    """Reduce clutter: at most ~nx/ny major ticks on linear axes."""
    from matplotlib.ticker import MaxNLocator
    if ax.get_xscale() == 'linear':
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nx, prune=None))
    if ax.get_yscale() == 'linear':
        ax.yaxis.set_major_locator(MaxNLocator(nbins=ny, prune=None))


# ------------------------------------------------------------------ topology
def _assigned_connections(num_inputs, hidden_sizes):
    conns = []
    inp = list(range(num_inputs))
    if len(hidden_sizes) == 1:
        nH1 = hidden_sizes[0]
        h1 = list(range(num_inputs, num_inputs + nH1)); out = num_inputs + nH1
        for h in h1:
            for i in inp:
                conns.append((h, i, 'in'))
        for h in h1:
            conns.append((out, h, 'out'))
    else:
        nH1, nH2 = hidden_sizes
        h1 = list(range(num_inputs, num_inputs + nH1))
        h2 = list(range(num_inputs + nH1, num_inputs + nH1 + nH2))
        out = num_inputs + nH1 + nH2
        for h in h1:
            for i in inp:
                conns.append((h, i, 'in'))
        for hh in h2:
            for h in h1:
                conns.append((hh, h, 'h'))
        for hh in h2:
            conns.append((out, hh, 'out'))
    return conns


def draw_topology(ax, x, y, num_inputs, hidden_topos, out_topo, weights,
                  spatial_scale=1e-4, input_labels=None, show_coords=False,
                  min_distance_mm=2.5, r_node=1.5, grid_mm=1.0, axes_off=False):
    """Draw a spatial topology on ax (positions in grid units -> mm).
    Nodes and the keep-out halo are drawn in millimetre units on a grid whose
    cell size equals the minimum colony spacing, so the 2.5 mm constraint is
    visible directly."""
    if hidden_topos and isinstance(hidden_topos[0], list):
        hidden_layers = hidden_topos
    else:
        hidden_layers = [list(hidden_topos)]
    hidden_sizes = [len(h) for h in hidden_layers]
    ss = spatial_scale * 1e3
    x = np.asarray(x, float) * ss; y = np.asarray(y, float) * ss
    w = np.asarray(weights, float)
    conns = _assigned_connections(num_inputs, hidden_sizes)
    n = len(x); out_idx = n - 1
    wmax = w.max() if w.size and w.max() > 0 else 1.0
    ecol = {'in': COL['edge_in'], 'h': COL['edge_h'], 'out': COL['edge_out']}

    # edges (curved, width/alpha ~ weight)
    for k, (ti, fi, et) in enumerate(conns):
        wk = w[k] if k < len(w) else wmax
        frac = wk / wmax
        p = FancyArrowPatch((x[fi], y[fi]), (x[ti], y[ti]),
                            connectionstyle="arc3,rad=0.18",
                            arrowstyle='-', lw=0.8 + 4.5 * frac,
                            color=ecol[et], alpha=0.30 + 0.6 * frac, zorder=1)
        ax.add_patch(p)

    # node layers + labels
    layer_of, label_of = {}, {}
    for i in range(num_inputs):
        layer_of[i] = 'input'
        label_of[i] = (input_labels[i] if input_labels else f'I$_{{{i+1}}}$')
    cur = num_inputs
    for li, layer in enumerate(hidden_layers, 1):
        for t in layer:
            layer_of[cur] = 'hidden2' if (li == 2) else 'hidden1'
            label_of[cur] = t; cur += 1
    layer_of[out_idx] = 'output'; label_of[out_idx] = out_topo

    cx, cy = x.mean(), y.mean()
    for i in range(n):
        lay = layer_of[i]
        # node as a millimetre-scale disk (keep-out rings removed: the 2.5 mm
        # grid and mm axis already convey the minimum-spacing scale)
        ax.add_patch(Circle((x[i], y[i]), r_node, facecolor=COL[lay],
                            edgecolor='white', lw=1.8, zorder=3))
        if lay == 'input' and (input_labels and len(label_of[i]) > 3):
            dx, dy = x[i] - cx, y[i] - cy
            nrm = (dx*dx + dy*dy) ** 0.5 or 1
            ax.text(x[i] + (r_node + 1.6)*dx/nrm, y[i] + (r_node + 1.6)*dy/nrm,
                    label_of[i], ha='left' if dx >= 0 else 'right',
                    va='bottom' if dy >= 0 else 'top',
                    fontsize=NODE_LABEL, color=COL['input'], zorder=5, clip_on=False)
        else:
            ax.text(x[i], y[i], label_of[i], ha='center', va='center',
                    color='white', fontsize=NODE_LABEL, fontweight='bold', zorder=4)
        if show_coords:
            ax.annotate(f'({x[i]/ss:.0f},{y[i]/ss:.0f})', (x[i], y[i]),
                        textcoords='offset points', xytext=(0, -20),
                        ha='center', fontsize=7, color='0.5', zorder=4)

    # seed data limits (patches alone do not autoscale), then pad
    ax.scatter(x, y, s=1, c='none')
    ax.set_aspect('equal', adjustable='box')
    # zoom to the colonies (not the whole 0-25 mm field), tight margin so the
    # network fills the panel. 1 mm graph-paper grid; 1 unit = 0.1 mm.
    # Long input labels (e.g. miR names) sit outside the nodes, so leave room.
    long_labels = bool(input_labels) and any(
        len(str(l)) > 3 for l in (input_labels[:num_inputs] if input_labels else []))
    pad = r_node + (5.5 if long_labels else 1.2)
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(y.min() - pad, y.max() + pad)

    # graph-paper grid: 1 mm cells (minor), labels every 5 mm (major)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(grid_mm))        # grid every 1 mm
    ax.yaxis.set_minor_locator(MultipleLocator(grid_mm))
    ax.grid(True, which='minor', color=COL['grid'], lw=0.5, alpha=0.7)
    ax.grid(True, which='major', color=COL['grid'], lw=0.9)
    ax.set_axisbelow(True)
    if axes_off:
        # just the grid: no x/y axis labels, no tick labels, no frame box
        ax.tick_params(which='both', length=0, labelbottom=False, labelleft=False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    else:
        ax.tick_params(which='both', length=5, width=1.4, labelsize=TOPO_TICK,
                       color=COL['grid'])
        # no outer frame box: drop the spines, keep gridlines and tick labels
        for sp in ax.spines.values():
            sp.set_visible(False)
        # axis in mm (grid-cell size is noted in the legend instead)
        ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')

    # legend: node layers (+ grid-size entry). One hidden layer -> "Hidden";
    # two -> "Hidden 1" / "Hidden 2".
    if len(hidden_layers) == 1:
        present = [('input', 'Input'), ('hidden1', 'Hidden'), ('output', 'Output')]
    else:
        present = [('input', 'Input'), ('hidden1', 'Hidden 1'),
                   ('hidden2', 'Hidden 2'), ('output', 'Output')]
    have = {layer_of[i] for i in range(n)}
    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=COL[k],
                      markersize=13, label=lbl) for k, lbl in present if k in have]
    # grid-size entry (a small open square = one grid cell)
    handles.append(Line2D([0], [0], marker='s', markerfacecolor='none',
                   markeredgecolor=COL['grid'], markeredgewidth=1.6, ls='none',
                   markersize=14, label=f'grid = {grid_mm:.0f} mm'))
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.0),
              handletextpad=0.4, borderaxespad=0)


# ------------------------------------------------------------------ logic 4-panel
def logic_four_panel(X, out_train, out_pred, gate_name,
                     truth_states, truth_vals, fold_change,
                     x, y, num_inputs, hidden_topos, out_topo, weights,
                     path_no_ext, spatial_scale=1e-4):
    """
    X: (n,2) inputs (molar). out_train/out_pred: (n,) reporter outputs.
    truth_states: ['00','10','01','11']; truth_vals: 4 reporter levels (log10).
    """
    apply_style()
    fig = plt.figure(figsize=(12.0, 9.4))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.62)
    lx = np.log10(X[:, 0]); ly = np.log10(X[:, 1])

    for ax, out, lab in [(fig.add_subplot(gs[0, 0]), out_train, 'A'),
                         (fig.add_subplot(gs[0, 1]), out_pred, 'B')]:
        sc = ax.scatter(lx, ly, c=np.log10(out), cmap=CMAP, s=9,
                        edgecolors='none', rasterized=True)
        ax.text(0.0, 1.03, lab, transform=ax.transAxes, fontweight='bold',
                fontsize=PANEL_LABEL, va='bottom', ha='left')
        ax.set_xlabel(r'$X_1$ ($\log_{10}$ M)'); ax.set_ylabel(r'$X_2$ ($\log_{10}$ M)')
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(r'output ($\log_{10}$)', fontsize=CBAR_LABEL_SIZE)
        cb.outline.set_visible(False)

    # C truth table
    axc = fig.add_subplot(gs[1, 0])
    cols = [COL['on'] if v >= (max(truth_vals) + min(truth_vals)) / 2
            else COL['off'] for v in truth_vals]
    bars = axc.bar(truth_states, truth_vals, color=cols, width=0.62,
                   edgecolor='white', linewidth=1.2)
    for b, v in zip(bars, truth_vals):
        axc.text(b.get_x() + b.get_width()/2, v + 0.08, f'{v:.2f}',
                 ha='center', va='bottom', fontsize=BAR_VALUE, rotation=40)
    axc.set_ylim(0, max(truth_vals) * 1.42)   # headroom so the tilted labels clear bars
    axc.set_ylabel(r'output ($\log_{10}$)'); axc.set_xlabel('input state')
    axc.text(0.0, 1.03, 'C', transform=axc.transAxes, fontweight='bold',
             fontsize=PANEL_LABEL, va='bottom', ha='left')
    axc.text(0.97, 0.98, f'fold-change\n{_fold_plain(fold_change)}',
             transform=axc.transAxes, ha='right', va='top', fontsize=ANNOT_SIZE,
             color='0.25')

    # D topology
    axd = fig.add_subplot(gs[1, 1])
    draw_topology(axd, x, y, num_inputs, hidden_topos, out_topo, weights,
                  spatial_scale=spatial_scale)
    axd.text(0.0, 1.03, 'D', transform=axd.transAxes, fontweight='bold',
             fontsize=PANEL_LABEL, va='bottom', ha='left')

    save(fig, path_no_ext); plt.close(fig)


# ------------------------------------------------------------------ activation
def activation_curves(K_hp, n_hp, K_lp, n_lp, window, path_no_ext,
                      ymin=0, ymax=1):
    apply_style()
    x = np.logspace(np.log10(window[0]), np.log10(window[1]), 400)
    hp = ymin + (ymax - ymin) * x**n_hp / (K_hp**n_hp + x**n_hp)
    lp = ymin + (ymax - ymin) * K_lp**n_lp / (K_lp**n_lp + x**n_lp)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.semilogx(x, hp, color=COL['off'], lw=2.6, label='HP (high-pass)')
    ax.semilogx(x, lp, color=COL['on'], lw=2.6, ls='--', label='LP (low-pass)')
    ax.set_xlabel('input AHL (M)'); ax.set_ylabel('output')
    ax.set_xlim(window); ax.legend(loc='center right')
    save(fig, path_no_ext); plt.close(fig)


# ==============================================================================
# Additional figure builders (binary bars, KIRC composite, analysis)
# ==============================================================================
def grouped_bars(labels, desired, predicted, path_no_ext, xlabel='input'):
    """Desired vs Predicted grouped bars (log10 output) for multi-input tasks."""
    apply_style()
    desired = np.log10(np.asarray(desired, float))
    predicted = np.log10(np.asarray(predicted, float))
    xi = np.arange(len(labels)); w = 0.4
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    _gradient_bars(ax, xi - w/2, desired, w, COL['off'])
    _gradient_bars(ax, xi + w/2, predicted, w, COL['on'])
    ax.set_xticks(xi); ax.set_xticklabels(labels)
    ax.set_xlim(-0.7, len(labels) - 0.3)
    ax.set_ylim(0, max(desired.max(), predicted.max()) * 1.12)
    ax.set_xlabel(xlabel); ax.set_ylabel(r'output ($\log_{10}$)')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL['off'], label='Desired'),
                       Patch(color=COL['on'], label='Predicted')],
              loc='upper right', ncol=2)
    save(fig, path_no_ext); plt.close(fig)


def confusion_heatmap(ax, cm, labels=('Normal', 'KIRC')):
    cmn = cm.astype(float) / cm.sum()
    im = ax.imshow(cmn, cmap='cividis', vmin=0, vmax=cmn.max())
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f'{cmn[i, j]:.3f}', ha='center', va='center',
                    color='white' if cmn[i, j] < 0.5*cmn.max() else 'black',
                    fontsize=BAR_VALUE, fontweight='bold')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_aspect('equal')
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def kirc_composite(Xn, y_true, y_pred, features, cm,
                   K_hp, n_hp, K_lp, n_lp, window,
                   x, y, num_inputs, hidden_topos, out_topo, weights,
                   path_no_ext):
    """Disease classifier: 2 panels on top (predicted labels; correct vs wrong),
    3 on the bottom (confusion matrix; activations; topology)."""
    apply_style()
    fig = plt.figure(figsize=(15.5, 11.4))
    # nested layout: top row taller (bigger 3D panels), independent spacing
    outer = fig.add_gridspec(2, 1, hspace=0.30, height_ratios=[1.32, 1.0])
    top = outer[0].subgridspec(1, 2, wspace=0.12)
    bot = outer[1].subgridspec(1, 3, wspace=0.52)

    def scatter3d(subspec, groups, legend):
        ax = fig.add_subplot(subspec, projection='3d')
        # white panes (drop the default grey 3D background)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            axis._axinfo['grid'].update(color='#DDDDDD', linewidth=0.8)
        for c, (mask, lab) in groups.items():
            # filled markers, low opacity so dense clusters stay readable
            ax.scatter(Xn[mask, 0], Xn[mask, 1], Xn[mask, 2], s=26,
                       c=c, alpha=0.35, depthshade=False, edgecolors='none',
                       label=lab)
        ax.set_xlabel(features[0], labelpad=10, fontsize=D3_LABEL)
        ax.set_ylabel(features[1], labelpad=10, fontsize=D3_LABEL)
        ax.set_zlabel(features[2], labelpad=10, fontsize=D3_LABEL)
        ax.tick_params(labelsize=D3_TICK)
        if legend:
            leg = ax.legend(loc='upper left', fontsize=LEGEND_SIZE, bbox_to_anchor=(-0.02, 1.02))
            for lh in leg.legend_handles:        # full-opacity legend swatches
                lh.set_alpha(1.0)
        return ax

    corr = (y_true == y_pred)
    # top row: predicted labels, then correct vs incorrect
    a = scatter3d(top[0, 0], {COL['off']: (y_pred == 0, 'Pred Normal'),
                              COL['on']: (y_pred == 1, 'Pred KIRC')}, True)
    b = scatter3d(top[0, 1], {COL['correct']: (corr, 'Correct'),
                              COL['wrong']: (~corr, 'Incorrect')}, True)

    # bottom row: confusion matrix, activations, topology.
    # No colorbar: each cell is annotated with its fraction, so it is redundant.
    axc = fig.add_subplot(bot[0, 0])
    confusion_heatmap(axc, cm)

    axd = fig.add_subplot(bot[0, 1])
    xx = np.logspace(np.log10(window[0]), np.log10(window[1]), 400)
    hp = xx**n_hp / (K_hp**n_hp + xx**n_hp)
    lp = K_lp**n_lp / (K_lp**n_lp + xx**n_lp)
    axd.semilogx(xx, hp, color=COL['off'], lw=2.6, label='HP')
    axd.semilogx(xx, lp, color=COL['on'], lw=2.6, ls='--', label='LP')
    axd.set_xlabel('input AHL (M)'); axd.set_ylabel('output'); axd.legend()

    axe = fig.add_subplot(bot[0, 2])
    draw_topology(axe, x, y, num_inputs, hidden_topos, out_topo, weights,
                  input_labels=features)

    for ax, lab in [(a, 'A'), (b, 'B'), (axc, 'C'), (axd, 'D'), (axe, 'E')]:
        ax.text2D(0.0, 1.02, lab, transform=ax.transAxes, fontweight='bold',
                  fontsize=PANEL_LABEL) if hasattr(ax, 'text2D') else \
            ax.text(0.0, 1.03, lab, transform=ax.transAxes, fontweight='bold',
                    fontsize=PANEL_LABEL, va='bottom', ha='left')
    save(fig, path_no_ext); plt.close(fig)


# -------- new-analysis figures (read the CSVs the analysis scripts produced) ---
def fig_time_sensitivity(csv_path, path_no_ext, highlight_h=9.0):
    """Weight envelope (min-max band) collapsing as assay time grows; the usable
    graded regime is shaded and the operating point marked."""
    apply_style()
    d = np.genfromtxt(csv_path, delimiter=',', names=True)
    t = d['t_hours']
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.fill_between(t, d['w_min'], d['w_max'], color=COL['off'], alpha=0.22,
                    label='weight range (min-max)')
    ax.plot(t, d['w_median'], '-o', color=COL['off'], lw=2.6, label='median weight')
    ax.axvline(highlight_h, color=COL['on'], lw=2.2)
    ax.text(highlight_h, ax.get_ylim()[1], ' ~9 h', color=COL['on'],
            fontsize=ANNOT_SIZE, ha='left', va='top')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('assay time (h)'); ax.set_ylabel('connection weight')
    ax.legend(loc='lower left')
    save(fig, path_no_ext); plt.close(fig)


def fig_noise(csv_path, path_no_ext):
    apply_style()
    d = np.genfromtxt(csv_path, delimiter=',', names=True)
    s = d['sigma_decades']; m = d['acc_mean']*100; sd = d['acc_std']*100
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.fill_between(s, m - sd, m + sd, color=COL['off'], alpha=0.22)
    ax.plot(s, m, '-o', color=COL['off'], lw=2.6, markersize=8)
    ax.axhline(50, color='0.7', ls=':', lw=1.4)
    ax.text(s.max(), 51, 'chance', color='0.5', fontsize=ANNOT_SIZE, ha='right', va='bottom')
    ax.set_xlabel('input noise width (decades)'); ax.set_ylabel('accuracy (%)')
    ax.set_ylim(40, 103)
    save(fig, path_no_ext); plt.close(fig)


def fig_repeated(csv_path, path_no_ext):
    """Accuracy across seeds as a jittered strip with a mean +/- SD band."""
    apply_style()
    d = np.genfromtxt(csv_path, delimiter=',', names=True)
    acc = np.atleast_1d(d['train_accuracy']) * 100
    mu, sd = acc.mean(), acc.std()
    fig, ax = plt.subplots(figsize=(5.0, 4.8))
    ax.axhspan(mu - sd, mu + sd, color=COL['off'], alpha=0.18)
    ax.axhline(mu, color=COL['off'], lw=2.4)
    ax.scatter(np.random.normal(0, 0.05, len(acc)), acc, s=90, color=COL['on'],
               edgecolors='white', linewidths=1.2, zorder=3)
    ax.text(0.34, mu, f'{mu:.1f}$\\pm${sd:.1f}%', color=COL['off'], fontsize=ANNOT_SIZE,
            va='center')
    ax.set_xlim(-0.5, 0.6); ax.set_xticks([])
    ax.set_ylabel('accuracy (%)'); ax.set_xlabel('independent runs')
    save(fig, path_no_ext); plt.close(fig)


def fig_kirc_cv(csv_path, path_no_ext):
    apply_style()
    import csv as _csv
    rows = list(_csv.DictReader(open(csv_path)))
    methods = ['SBANN', 'Logistic', 'Random']
    metrics = ['BalancedAcc', 'Sensitivity', 'Specificity', 'F1']
    nice = {'BalancedAcc': 'Balanced\nacc.', 'Sensitivity': 'Sensitivity',
            'Specificity': 'Specificity', 'F1': 'F1'}
    data = {m: {r['metric']: (float(r['mean']), float(r['std']))
                for r in rows if r['method'] == m} for m in methods}
    xi = np.arange(len(metrics)); w = 0.26
    colmap = {'SBANN': COL['on'], 'Logistic': COL['off'], 'Random': '#B0B0B0'}
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for k, m in enumerate(methods):
        means = [data[m][mm][0] for mm in metrics]
        errs = [data[m][mm][1] for mm in metrics]
        bars = ax.bar(xi + (k-1)*w, means, w, yerr=errs, capsize=3, label=m,
                      color=colmap[m], edgecolor='white', linewidth=1.2)
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width()/2, v + 0.015, f'{v:.2f}',
                    ha='center', va='bottom', fontsize=ANNOT_SIZE, color='0.3')
    ax.set_xticks(xi); ax.set_xticklabels([nice[mm] for mm in metrics])
    ax.set_ylabel('score'); ax.set_ylim(0, 1.12)
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.12))
    save(fig, path_no_ext); plt.close(fig)


def fig_crosstalk(W_path, path_no_ext):
    apply_style()
    W = np.load(W_path)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(np.log10(W + 1e-300), cmap='viridis')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r'$\log_{10}$ diffusion weight', fontsize=CBAR_LABEL_SIZE)
    ax.set_xlabel('source colony'); ax.set_ylabel('target colony')
    save(fig, path_no_ext); plt.close(fig)


def binary_composite(labels, desired, predicted, x, y, num_inputs,
                     hidden_topos, out_topo, weights, path_no_ext,
                     input_labels=None, xlabel='input'):
    """Multi-input classifier, original manuscript layout (stacked):
    A (top) network outputs across the inputs, desired vs predicted;
    B (bottom) optimized spatial topology."""
    apply_style()
    fig = plt.figure(figsize=(7.6, 10.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.28)

    # A: desired vs predicted outputs across the input values
    axb = fig.add_subplot(gs[0, 0])
    des = np.log10(np.asarray(desired, float)); pre = np.log10(np.asarray(predicted, float))
    xi = np.arange(len(labels)); w = 0.4
    axb.bar(xi - w/2, des, w, color=COL['off'], label='Desired', edgecolor='white')
    axb.bar(xi + w/2, pre, w, color=COL['on'], label='Predicted', edgecolor='white')
    axb.set_xticks(xi); axb.set_xticklabels(labels); axb.set_xlabel(xlabel)
    axb.set_ylabel(r'output ($\log_{10}$)')
    axb.legend(ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.14))
    axb.text(0.0, 1.03, 'A', transform=axb.transAxes, fontweight='bold',
             fontsize=PANEL_LABEL, va='bottom')

    # B: topology (grid with mm axis, curved arrows)
    axt = fig.add_subplot(gs[1, 0])
    draw_topology(axt, x, y, num_inputs, hidden_topos, out_topo, weights,
                  input_labels=input_labels)
    axt.text(0.0, 1.03, 'B', transform=axt.transAxes, fontweight='bold',
             fontsize=PANEL_LABEL, va='bottom')
    save(fig, path_no_ext); plt.close(fig)


# ==============================================================================
# INDIVIDUAL PANELS (one figure each, to stitch in Illustrator)
# ==============================================================================
def fig_scatter(X, out, path_no_ext, label1=r'I$_1$ ($\log_{10}$ M)',
                label2=r'I$_2$ ($\log_{10}$ M)', cbar_label=r'output ($\log_{10}$)',
                style='dots'):
    """style='dots'   -> scatter of the sampled points (default);
       style='region' -> smooth filled decision regions."""
    apply_style()
    lx = np.log10(X[:, 0]); ly = np.log10(X[:, 1]); z = np.log10(out)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    if style == 'region':
        sc = ax.tricontourf(lx, ly, z, levels=14, cmap=CMAP)
        ax.set_xlim(lx.min(), lx.max()); ax.set_ylim(ly.min(), ly.max())
    else:
        sc = ax.scatter(lx, ly, c=z, cmap=CMAP, s=11, edgecolors='none', rasterized=True)
    ax.set_xlabel(label1); ax.set_ylabel(label2)
    _fewer_ticks(ax, 5, 5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=CBAR_LABEL_SIZE); cb.outline.set_visible(False)
    save(fig, path_no_ext); plt.close(fig)


def fig_truth_bars(states, vals, fold_change, path_no_ext):
    apply_style()
    vals = np.asarray(vals, float)
    cols = [COL['on'] if v >= (vals.max() + vals.min()) / 2 else COL['off'] for v in vals]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    xi = np.arange(len(states))
    for xpos, v, col in zip(xi, vals, cols):
        _gradient_bars(ax, xpos, v, 0.62, col)
    for xpos, v in zip(xi, vals):
        ax.text(xpos, v + 0.08, f'{v:.2f}', ha='center', va='bottom', fontsize=BAR_VALUE)
    ax.set_xticks(xi); ax.set_xticklabels(states)
    ax.set_xlim(-0.6, len(states) - 0.4)
    ax.set_ylim(0, vals.max() * 1.20)
    ax.set_ylabel(r'output ($\log_{10}$)'); ax.set_xlabel('input state')
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(5))   # y only; x is categorical
    ax.text(0.97, 0.95, f'fold-change {_fold_abs(fold_change)}',
            transform=ax.transAxes, ha='right', va='top', fontsize=ANNOT_SIZE, color='0.25')
    save(fig, path_no_ext); plt.close(fig)


def _fold_abs(log10_fold):
    """Absolute fold-change as a compact label, e.g. 3.5K, 12, 1.2M."""
    x = 10 ** float(log10_fold)
    if x >= 1e6:
        return f'$\\approx${x/1e6:.1f}M$\\times$'
    if x >= 1e3:
        return f'$\\approx${x/1e3:.1f}K$\\times$'
    return f'$\\approx${x:.0f}$\\times$'


def _fold_plain(log10_fold):
    """Absolute fold-change as a plain number with a ~ prefix, e.g. ~3500.
    Rounded to 2 significant figures; a thousands comma only above 10,000."""
    import math
    x = 10 ** float(log10_fold)
    if x <= 0:
        return '~1'
    d = math.floor(math.log10(x))
    r = round(x, -(d - 1))          # 2 significant figures
    r = int(round(r))
    return f'~{r:,}' if r >= 10000 else f'~{r}'


def fig_topology(x, y, num_inputs, hidden_topos, out_topo, weights, path_no_ext,
                 input_labels=None, spatial_scale=1e-4, axes_off=True):
    apply_style()
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    draw_topology(ax, x, y, num_inputs, hidden_topos, out_topo, weights,
                  spatial_scale=spatial_scale, input_labels=input_labels,
                  axes_off=axes_off)
    save(fig, path_no_ext); plt.close(fig)


def fig_confusion(cm, path_no_ext, labels=('Normal', 'KIRC')):
    apply_style()
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = confusion_heatmap(ax, cm, labels)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    save(fig, path_no_ext); plt.close(fig)


def fig_activation(K_hp, n_hp, K_lp, n_lp, window, path_no_ext):
    activation_curves(K_hp, n_hp, K_lp, n_lp, window, path_no_ext, ymin=0, ymax=1)


def fig_scatter3d(Xn, groups, feats, path_no_ext):
    """groups: list of (mask, color, label)."""
    apply_style()
    fig = plt.figure(figsize=(6.0, 5.4))
    ax = fig.add_subplot(111, projection='3d')
    for mask, c, lab in groups:
        ax.scatter(Xn[mask, 0], Xn[mask, 1], Xn[mask, 2], s=16, c=c,
                   depthshade=False, edgecolors='none', label=lab)
    ax.set_xlabel(feats[0], labelpad=6); ax.set_ylabel(feats[1], labelpad=6)
    ax.set_zlabel(feats[2], labelpad=6)
    ax.legend(loc='upper left', fontsize=LEGEND_SIZE)
    save(fig, path_no_ext); plt.close(fig)


# ==============================================================================
# Gradient bars + combined analysis figure
# ==============================================================================
def _gradient_bars(ax, xs, heights, width, color, zorder=2):
    """Vertical-gradient bars (dark at base -> light at top), clean white edge."""
    import matplotlib.colors as mcolors
    from matplotlib.patches import Rectangle
    c = np.array(mcolors.to_rgb(color)); light = c + (1 - c) * 0.62
    cmap = LinearSegmentedColormap.from_list('gb', [c, light])
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    for x, h in zip(np.atleast_1d(xs), np.atleast_1d(heights)):
        if h <= 0:
            continue
        im = ax.imshow(grad, extent=[x - width/2, x + width/2, 0, h], origin='lower',
                       aspect='auto', cmap=cmap, vmin=0, vmax=1, zorder=zorder)
        im.set_clip_path(Rectangle((x - width/2, 0), width, h, transform=ax.transData))
        ax.add_patch(Rectangle((x - width/2, 0), width, h, fill=False,
                     edgecolor='white', lw=1.0, zorder=zorder + 0.1))


def fig_analysis_composite(time_csv, noise_csv, repeated_csv, cv_csv, path_no_ext):
    """One 2x2 figure: (A) time sensitivity, (B) noise, (C) reproducibility,
    (D) KIRC cross-validation with gradient bars."""
    import os, csv as _csv
    apply_style()
    fig = plt.figure(figsize=(13.0, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.34)

    # A time sensitivity
    axA = fig.add_subplot(gs[0, 0])
    if os.path.exists(time_csv):
        d = np.genfromtxt(time_csv, delimiter=',', names=True); t = d['t_hours']
        axA.fill_between(t, d['w_min'], d['w_max'], color=COL['off'], alpha=0.22,
                         label='weight range')
        axA.plot(t, d['w_median'], '-o', color=COL['off'], lw=2.6, label='median')
        axA.axvline(9.0, color=COL['on'], lw=2.2)
        axA.text(9.0, axA.get_ylim()[1], ' ~9 h', color=COL['on'], fontsize=ANNOT_SIZE,
                 ha='left', va='top')
        axA.set_xscale('log'); axA.set_yscale('log')
        axA.set_xlabel('assay time (h)'); axA.set_ylabel('connection weight')
        axA.legend(loc='lower left', fontsize=LEGEND_SIZE)

    # B noise  (gradient-filled area chart)
    axB = fig.add_subplot(gs[0, 1])
    if os.path.exists(noise_csv):
        d = np.genfromtxt(noise_csv, delimiter=',', names=True)
        s = d['sigma_decades']; m = d['acc_mean']*100; sd = d['acc_std']*100
        _gradient_fill(axB, s, m, 40, COL['off'], alpha=0.85)
        axB.fill_between(s, m - sd, m + sd, color=COL['off'], alpha=0.18, zorder=2)
        axB.plot(s, m, color=COL['off'], lw=2.8, zorder=4)
        axB.scatter(s, m, c=m, cmap=CMAP, s=90, edgecolors='white', linewidths=1.2,
                    zorder=5)
        axB.axhline(50, color='0.7', ls=':', lw=1.4)
        axB.text(s.max(), 51, 'chance', color='0.5', fontsize=ANNOT_SIZE, ha='right', va='bottom')
        axB.set_xlim(s.min(), s.max()); axB.set_ylim(40, 103)
        axB.set_xlabel('input noise width (decades)'); axB.set_ylabel('accuracy (%)')

    # C reproducibility  (box + jittered points showing the run-to-run spread)
    axC = fig.add_subplot(gs[1, 0])
    if os.path.exists(repeated_csv):
        import matplotlib.colors as _mc
        d = np.genfromtxt(repeated_csv, delimiter=',', names=True)
        acc = np.atleast_1d(d['train_accuracy'])*100; mu, sdv = acc.mean(), acc.std()
        base = np.array(_mc.to_rgb(COL['off'])); light = base + (1 - base) * 0.60
        axC.boxplot(acc, positions=[0], widths=0.5, showfliers=False,
                    patch_artist=True,
                    boxprops=dict(facecolor=light, edgecolor=COL['off'], lw=1.6),
                    medianprops=dict(color='0.15', lw=2.2),
                    whiskerprops=dict(color=COL['off'], lw=1.6),
                    capprops=dict(color=COL['off'], lw=1.6))
        jit = (np.random.RandomState(0).rand(len(acc)) - 0.5) * 0.24
        axC.scatter(jit, acc, s=80, color=COL['off'], alpha=0.8,
                    edgecolors='white', linewidths=0.9, zorder=3)
        axC.text(0.97, 0.97, f'mean {mu:.1f}% $\\pm$ {sdv:.1f}\n(n = {len(acc)})',
                 transform=axC.transAxes, ha='right', va='top', fontsize=ANNOT_SIZE, color='0.4')
        axC.set_xlim(-0.6, 0.75); axC.set_xticks([])
        axC.set_ylabel('accuracy (%)'); axC.set_xlabel('independent runs')

    # D KIRC cross-validation (grouped bars per method)
    axD = fig.add_subplot(gs[1, 1])
    if os.path.exists(cv_csv):
        rows = list(_csv.DictReader(open(cv_csv)))
        metrics = ['BalancedAcc', 'Sensitivity', 'Specificity', 'F1']
        labels = ['Bal. acc.', 'Sens.', 'Spec.', 'F1']
        order = ['Random', 'Logistic', 'SBANN']
        colmap = {'SBANN': COL['on'], 'Logistic': COL['off'], 'Random': '#9AA0A6'}
        data = {mth: {r['metric']: float(r['mean']) for r in rows if r['method'] == mth}
                for mth in order}
        xi = np.arange(len(metrics)); w = 0.26
        for i, m in enumerate(order):
            vals = [data.get(m, {}).get(mm, 0.0) for mm in metrics]
            axD.bar(xi + (i - 1) * w, vals, w, color=colmap[m], label=m,
                    edgecolor='white', linewidth=1.0)
        axD.set_xticks(xi); axD.set_xticklabels(labels)
        axD.set_ylabel('score'); axD.set_ylim(0, 1.18)
        axD.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.15),
                   fontsize=LEGEND_SIZE, columnspacing=1.0, handletextpad=0.4)

    for ax, lab in [(axA, 'A'), (axB, 'B'), (axC, 'C'), (axD, 'D')]:
        ax.text(0.0, 1.03, lab, transform=ax.transAxes, fontweight='bold',
                fontsize=PANEL_LABEL, va='bottom', ha='left')
    save(fig, path_no_ext); plt.close(fig)


def _beeswarm(ax, values, xcenter=0.0, width=0.30, color=None, size=85):
    """Beeswarm: points close in y are spread side by side instead of overlapping."""
    v = np.sort(np.asarray(values, float)); n = len(v); xs = np.zeros(n)
    if n > 1:
        span = (v.max() - v.min()) or 1.0
        gap = span * 0.045
        cl = np.zeros(n, int); c = 0
        for i in range(1, n):
            cl[i] = cl[i-1] if (v[i] - v[i-1] < gap) else (c := c + 1)
        for cc in np.unique(cl):
            idx = np.where(cl == cc)[0]; m = len(idx)
            xs[idx] = (np.arange(m) - (m - 1) / 2.0) * (width / max(m, 1))
    ax.scatter(xcenter + xs, v, s=size, color=color, edgecolors='white',
               linewidths=1.0, zorder=3)


def _radar(ax, categories, series, colors):
    """Radar with concentric circular rings and outward arrow spokes.
    series: {name: [values 0..1]} drawn in order (last on top)."""
    N = len(categories)
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels([])
    ax.set_xticks(ang); ax.set_xticklabels([])
    ax.grid(True, color='0.82', lw=0.9)                 # circular rings + faint spokes
    ax.spines['polar'].set_visible(False)
    # outward arrow spokes (extend beyond the outer ring)
    for a in ang:
        ax.annotate('', xy=(a, 1.12), xytext=(a, 0), annotation_clip=False,
                    arrowprops=dict(arrowstyle='-|>', color='0.55', lw=1.5,
                                    shrinkA=0, shrinkB=0), zorder=1)
    # filled polygons
    angc = np.concatenate([ang, ang[:1]])
    for (name, vals), c in zip(series.items(), colors):
        vv = np.concatenate([np.asarray(vals, float), [vals[0]]])
        ax.plot(angc, vv, color=c, lw=2.6, label=name, zorder=4)
        ax.fill(angc, vv, color=c, alpha=0.18, zorder=3)
    # axis labels beyond the arrowheads
    for a, lab in zip(ang, categories):
        ax.text(a, 1.28, lab, ha='center', va='center', fontsize=12.5, clip_on=False)


def _swarm_positions(values, width=0.32):
    """Return (sorted_values, x_offsets) for a beeswarm."""
    v = np.asarray(values, float); order = np.argsort(v); vs = v[order]
    n = len(vs); xs = np.zeros(n)
    if n > 1:
        span = (vs.max() - vs.min()) or 1.0; gap = span * 0.05
        cl = np.zeros(n, int); c = 0
        for i in range(1, n):
            cl[i] = cl[i-1] if (vs[i] - vs[i-1] < gap) else (c := c + 1)
        for cc in np.unique(cl):
            idx = np.where(cl == cc)[0]; m = len(idx)
            xs[idx] = (np.arange(m) - (m - 1) / 2.0) * (width / max(m, 1))
    return vs, xs


def _gradient_fill(ax, x, y, ybase, color, alpha=0.9):
    """Fill under curve (x,y) down to ybase with a vertical colour->white gradient."""
    import matplotlib.colors as mcolors
    from matplotlib.patches import Polygon
    c = np.array(mcolors.to_rgb(color))
    cmap = LinearSegmentedColormap.from_list('gf', [(1, 1, 1), c])
    x = np.asarray(x, float); y = np.asarray(y, float)
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    im = ax.imshow(grad, extent=[x.min(), x.max(), ybase, y.max()], origin='lower',
                   aspect='auto', cmap=cmap, alpha=alpha, zorder=1)
    verts = np.vstack([np.column_stack([x, y]),
                       np.column_stack([x[::-1], np.full_like(x, ybase)])])
    im.set_clip_path(Polygon(verts, closed=True, transform=ax.transData))
