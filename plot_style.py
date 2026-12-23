# ==============================================================================
# PLOT_STYLE.PY - Publication figure style + spatial-topology plot (common)
# ==============================================================================
# Applies one consistent publication style to every figure the modules produce:
#   * Arial (falls back to a generic sans), text kept EDITABLE in Illustrator
#     (pdf/ps fonttype 42, svg text not converted to paths)
#   * no frame box (top/right spines off), no grey grid lines
#   * ticks pointing outward, larger font sizes, thin clean axes
# Every figure is saved as BOTH .png (raster preview) and .pdf (vector, for
# Illustrator). Call apply_pub_style() once at the top of a run script.
# ==============================================================================

import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt

# Node colours by layer (colour-blind friendly, Wong palette)
LAYER_COLORS = {
    'input':   '#0072B2',   # blue
    'hidden1': '#009E73',   # green
    'hidden2': '#CC79A7',   # magenta
    'output':  '#D55E00',   # vermillion
}


def apply_pub_style():
    """Set global rcParams for publication-ready, Illustrator-editable figures."""
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'pdf.fonttype': 42,          # keep text as editable TrueType in PDF
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'axes.spines.top': False,    # no frame box
        'axes.spines.right': False,
        'axes.grid': False,          # no grey grid lines
        'xtick.direction': 'out',    # ticks point outward
        'ytick.direction': 'out',
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'axes.linewidth': 1.2,
        'font.size': 15,
        'axes.labelsize': 18,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 13,
        'legend.frameon': False,
        'figure.dpi': 120,
        'savefig.bbox': 'tight',
    })


def save_pub(fig, path_no_ext, dpi=600):
    """Save a figure as both .png and .pdf (vector) for publication."""
    fig.savefig(f"{path_no_ext}.png", dpi=dpi)
    fig.savefig(f"{path_no_ext}.pdf")


def _assigned_connections(num_inputs, hidden_sizes):
    """
    (to_idx, from_idx) pairs in the SAME order weights.py emits them, so the
    k-th weight maps to the k-th connection. Node order:
    [inputs, hidden1, (hidden2), output].
    """
    conns = []
    inputs = list(range(num_inputs))
    if len(hidden_sizes) == 1:
        nH1 = hidden_sizes[0]
        h1 = list(range(num_inputs, num_inputs + nH1))
        out_idx = num_inputs + nH1
        for h in h1:
            for i in inputs:
                conns.append((h, i))
        for h in h1:
            conns.append((out_idx, h))
    else:
        nH1, nH2 = hidden_sizes
        h1 = list(range(num_inputs, num_inputs + nH1))
        h2 = list(range(num_inputs + nH1, num_inputs + nH1 + nH2))
        out_idx = num_inputs + nH1 + nH2
        for h in h1:
            for i in inputs:
                conns.append((h, i))
        for hh in h2:
            for h in h1:
                conns.append((hh, h))
        for hh in h2:
            conns.append((out_idx, hh))
    return conns


def plot_spatial_topology(x_positions, y_positions, num_inputs, hidden_topologies,
                          output_topology, weights, config, title, path_no_ext,
                          input_labels=None):
    """
    Draw the optimised colony layout (the spatial topology / "wiring diagram").

    Colonies are placed at their physical positions (mm). Each ASSIGNED
    connection is drawn as a line whose width and opacity scale with the
    diffusion weight w in (0,1], so strong (short) couplings are heavy and weak
    (distal) ones are faint. Node colour = layer, node label = HP / LP.

    Parameters
    ----------
    x_positions, y_positions : node coordinates in "units" (as saved by run.py)
    num_inputs               : number of input colonies
    hidden_topologies        : ['HP','LP',...]  (1 layer) OR
                               [['HP',...], ['LP',...]]  (2 layers)
    output_topology          : 'HP' or 'LP'
    weights                  : flattened assigned-weight vector (weights.py order)
    config                   : module Config (for spatial_scale)
    title, path_no_ext       : figure title and output path (no extension)
    input_labels             : optional list of input names (e.g. miRNA names)
    """
    # hidden layer sizes
    if len(hidden_topologies) > 0 and isinstance(hidden_topologies[0], list):
        hidden_layers = hidden_topologies
    else:
        hidden_layers = [list(hidden_topologies)]
    hidden_sizes = [len(h) for h in hidden_layers]

    ss_mm = config.SPATIAL_PARAMS['spatial_scale'] * 1e3   # units -> mm
    x = np.asarray(x_positions, dtype=float) * ss_mm
    y = np.asarray(y_positions, dtype=float) * ss_mm
    weights = np.asarray(weights, dtype=float)

    conns = _assigned_connections(num_inputs, hidden_sizes)
    n_nodes = len(x)
    out_idx = n_nodes - 1

    # node -> (layer, label)
    layer_of = {}
    label_of = {}
    for i in range(num_inputs):
        layer_of[i] = 'input'
        label_of[i] = (input_labels[i] if input_labels else f'I{i+1}')
    cur = num_inputs
    for li, layer in enumerate(hidden_layers, start=1):
        for t in layer:
            layer_of[cur] = f'hidden{li}'
            label_of[cur] = t
            cur += 1
    layer_of[out_idx] = 'output'
    label_of[out_idx] = output_topology

    fig, ax = plt.subplots(figsize=(7.2, 6.0))

    # connections first (behind nodes)
    wmax = weights.max() if weights.size and weights.max() > 0 else 1.0
    for k, (to_i, from_i) in enumerate(conns):
        if k >= len(weights):
            break
        w = weights[k]
        frac = w / wmax
        lw = 0.6 + 4.0 * frac
        alpha = 0.20 + 0.70 * frac
        ax.plot([x[from_i], x[to_i]], [y[from_i], y[to_i]],
                '-', color='0.45', lw=lw, alpha=alpha, zorder=1,
                solid_capstyle='round')

    # nodes
    cx, cy = x.mean(), y.mean()
    drawn = set()
    for i in range(n_nodes):
        lay = layer_of[i]
        ax.scatter(x[i], y[i], s=460, c=LAYER_COLORS[lay],
                   edgecolors='white', linewidths=1.5, zorder=3,
                   label=lay if lay not in drawn else None)
        drawn.add(lay)
        if lay == 'input':
            # name placed OUTSIDE the marker (radially away from the layout
            # centre) so long names never overflow or overlap the graph
            dx, dy = x[i] - cx, y[i] - cy
            norm = (dx * dx + dy * dy) ** 0.5 or 1.0
            off = 1.4  # mm
            tx, ty = x[i] + off * dx / norm, y[i] + off * dy / norm
            ha = 'left' if dx >= 0 else 'right'
            va = 'bottom' if dy >= 0 else 'top'
            ax.text(tx, ty, label_of[i], ha=ha, va=va, fontsize=12,
                    color=LAYER_COLORS['input'], zorder=5, clip_on=False)
        else:
            # HP / LP fits inside the marker
            ax.text(x[i], y[i], label_of[i], ha='center', va='center',
                    color='white', fontsize=11, fontweight='bold', zorder=4)

    ax.set_xlabel('x position (mm)')
    ax.set_ylabel('y position (mm)')
    ax.set_title(title)
    ax.set_aspect('equal', adjustable='datalim')

    # legend outside the axes so it never overlaps the layout
    handles, labels = ax.get_legend_handles_labels()
    order = [l for l in ['input', 'hidden1', 'hidden2', 'output'] if l in labels]
    pretty = {'input': 'Input', 'hidden1': 'Hidden 1',
              'hidden2': 'Hidden 2', 'output': 'Output'}
    if order:
        hl = [handles[labels.index(l)] for l in order]
        ax.legend(hl, [pretty[l] for l in order],
                  loc='center left', bbox_to_anchor=(1.02, 0.5),
                  handletextpad=0.3, borderaxespad=0.0)

    fig.tight_layout()
    save_pub(fig, path_no_ext)
    plt.close(fig)
