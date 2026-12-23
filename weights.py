# ==============================================================================
# WEIGHTS.PY - Spatial Weight Calculation (Common for all modules)
# ==============================================================================
# Connection weights from spatial positions using a 2-D diffusion model.
#
#     w_ij = erfc( dx / (2*sqrt(D*t)) ) * erfc( dy / (2*sqrt(D*t)) )
#
# where dx, dy are the |x| and |y| separations (in metres) between the source
# colony j and the target colony i, D is the diffusion coefficient and t the
# diffusion time. erfc is the complementary error function, so w_ij lies in
# (0, 1]: it is an ATTENUATION factor (it can never amplify and is never
# negative). This is the quorum-sensing / diffusion reading of a synaptic
# weight used throughout the manuscript.
#
# ------------------------------------------------------------------------------
# Connectivity
# ------------------------------------------------------------------------------
# (1) Only the ASSIGNED feed-forward connections are built into the network
#     weight vector, i.e.  input -> hidden1 ( -> hidden2 ) -> output.
#     No within-layer coupling, no skip connections and no input->output
#     short-cuts are included in the model (the idealised-layout assumption).
#     The function `calculate_full_pairwise_weights()` below returns the
#     complete all-pairs diffusion matrix for the SAME layout;
#     analysis/crosstalk_analysis.py uses it to quantify how large the
#     off-pathway couplings are for an optimised geometry.
#
# (2) The physically-sensible parameter values (realistic D, assay-length t,
#     colony spacings of a few mm) live in each module's config.py.
#     See each config and the README for the design rule.
# ==============================================================================

import numpy as np
import math


def calculate_weights_from_positions(x_indices, y_indices, num_inputs, hidden_layer_sizes, config):
    """
    Calculate all ASSIGNED feed-forward connection weights from spatial
    positions.

    Weight Structure
    ----------------
    1 hidden layer : [Input->Hidden1, Hidden1->Output]
    2 hidden layers: [Input->Hidden1, Hidden1->Hidden2, Hidden2->Output]
    """
    weights = []

    diff_co = config.SPATIAL_PARAMS['diff_coefficient']
    time = config.SPATIAL_PARAMS['time_step']
    spatial_scale = config.SPATIAL_PARAMS['spatial_scale']

    num_hidden_layers = len(hidden_layer_sizes)
    input_indices = list(range(num_inputs))

    if num_hidden_layers == 1:
        nHN1 = hidden_layer_sizes[0]
        hidden1_start = num_inputs
        hidden1_end = num_inputs + nHN1
        output_idx = len(x_indices) - 1

        # inputs -> hidden1
        for h1_idx in range(hidden1_start, hidden1_end):
            for inp_idx in input_indices:
                weights.append(_calculate_single_weight(
                    x_indices, y_indices, h1_idx, inp_idx,
                    diff_co, time, spatial_scale))

        # hidden1 -> output
        for h1_idx in range(hidden1_start, hidden1_end):
            weights.append(_calculate_single_weight(
                x_indices, y_indices, output_idx, h1_idx,
                diff_co, time, spatial_scale))

    elif num_hidden_layers == 2:
        nHN1 = hidden_layer_sizes[0]
        nHN2 = hidden_layer_sizes[1]
        hidden1_start = num_inputs
        hidden1_end = num_inputs + nHN1
        hidden2_start = hidden1_end
        hidden2_end = hidden2_start + nHN2
        output_idx = len(x_indices) - 1

        # inputs -> hidden1
        for h1_idx in range(hidden1_start, hidden1_end):
            for inp_idx in input_indices:
                weights.append(_calculate_single_weight(
                    x_indices, y_indices, h1_idx, inp_idx,
                    diff_co, time, spatial_scale))

        # hidden1 -> hidden2
        for h2_idx in range(hidden2_start, hidden2_end):
            for h1_idx in range(hidden1_start, hidden1_end):
                weights.append(_calculate_single_weight(
                    x_indices, y_indices, h2_idx, h1_idx,
                    diff_co, time, spatial_scale))

        # hidden2 -> output
        for h2_idx in range(hidden2_start, hidden2_end):
            weights.append(_calculate_single_weight(
                x_indices, y_indices, output_idx, h2_idx,
                diff_co, time, spatial_scale))

    return np.array(weights)


def _calculate_single_weight(x_indices, y_indices, to_idx, from_idx,
                             diff_co, time, spatial_scale):
    """
    Single-connection diffusion weight:
        w = erfc(dx / 2 sqrt(Dt)) * erfc(dy / 2 sqrt(Dt))
    """
    delX = abs(x_indices[to_idx] - x_indices[from_idx]) * spatial_scale
    delY = abs(y_indices[to_idx] - y_indices[from_idx]) * spatial_scale

    denom = 2.0 * (diff_co * time) ** 0.5
    weight = math.erfc(delX / denom) * math.erfc(delY / denom)
    return weight


def calculate_full_pairwise_weights(x_indices, y_indices, config):
    """
    Return the COMPLETE symmetric all-pairs diffusion-weight matrix for the
    given layout (every colony to every other colony), regardless of which
    connections the network actually uses.

    Used by analysis/crosstalk_analysis.py to quantify the off-pathway
    coupling that the assigned-connectivity model neglects.

    Returns
    -------
    W : (N, N) ndarray   W[i, j] = diffusion weight between colony i and j,
                         with the diagonal set to 0 (self-coupling excluded).
    """
    diff_co = config.SPATIAL_PARAMS['diff_coefficient']
    time = config.SPATIAL_PARAMS['time_step']
    spatial_scale = config.SPATIAL_PARAMS['spatial_scale']

    n = len(x_indices)
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            W[i, j] = _calculate_single_weight(
                x_indices, y_indices, i, j, diff_co, time, spatial_scale)
    return W


def calculate_distance(x_indices, y_indices, min_distance):
    """True if every pair of colonies is at least `min_distance` apart."""
    for i in range(len(x_indices)):
        for j in range(i + 1, len(x_indices)):
            dist = ((x_indices[i] - x_indices[j]) ** 2 +
                    (y_indices[i] - y_indices[j]) ** 2) ** 0.5
            if dist < min_distance:
                return False
    return True


def get_weight_structure_info(num_inputs, hidden_layer_sizes):
    """Describe the weight-vector layout (debugging helper)."""
    num_hidden_layers = len(hidden_layer_sizes)

    if num_hidden_layers == 1:
        nHN1 = hidden_layer_sizes[0]
        input_to_hidden1 = num_inputs * nHN1
        hidden1_to_output = nHN1
        total = input_to_hidden1 + hidden1_to_output
        return {
            'num_hidden_layers': 1,
            'input_to_hidden1': input_to_hidden1,
            'hidden1_to_output': hidden1_to_output,
            'total_weights': total,
            'structure': f"{num_inputs} -> {nHN1} -> 1"
        }

    nHN1 = hidden_layer_sizes[0]
    nHN2 = hidden_layer_sizes[1]
    input_to_hidden1 = num_inputs * nHN1
    hidden1_to_hidden2 = nHN1 * nHN2
    hidden2_to_output = nHN2
    total = input_to_hidden1 + hidden1_to_hidden2 + hidden2_to_output
    return {
        'num_hidden_layers': 2,
        'input_to_hidden1': input_to_hidden1,
        'hidden1_to_hidden2': hidden1_to_hidden2,
        'hidden2_to_output': hidden2_to_output,
        'total_weights': total,
        'structure': f"{num_inputs} -> {nHN1} -> {nHN2} -> 1"
    }
