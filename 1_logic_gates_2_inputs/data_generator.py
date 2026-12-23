# ==============================================================================
# DATA_GENERATOR.PY - Logic Gate Functions (2 Inputs)
# ==============================================================================
# Generates training data for 2-input logic gates
# ==============================================================================

import numpy as np


def generate_OR(X, on_cutoff, off_cutoff):
    """
    OR gate: Output HIGH if either input is HIGH

    Truth table:
    0 0 → 0
    0 1 → 1
    1 0 → 1
    1 1 → 1
    """
    Y = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        if X[i, 0] > 1e-8 or X[i, 1] > 1e-8:
            Y[i] = on_cutoff
        else:
            Y[i] = off_cutoff
    return Y


def generate_NOR(X, on_cutoff, off_cutoff):
    """
    NOR gate: Output HIGH only if both inputs are LOW

    Truth table:
    0 0 → 1
    0 1 → 0
    1 0 → 0
    1 1 → 0
    """
    Y = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        if X[i, 0] < 1e-8 and X[i, 1] < 1e-8:
            Y[i] = on_cutoff
        else:
            Y[i] = off_cutoff
    return Y


def generate_AND(X, on_cutoff, off_cutoff):
    """
    AND gate: Output HIGH only if both inputs are HIGH

    Truth table:
    0 0 → 0
    0 1 → 0
    1 0 → 0
    1 1 → 1
    """
    Y = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        if X[i, 0] > 1e-8 and X[i, 1] > 1e-8:
            Y[i] = on_cutoff
        else:
            Y[i] = off_cutoff
    return Y


def generate_NAND(X, on_cutoff, off_cutoff):
    """
    NAND gate: Output HIGH unless both inputs are HIGH

    Truth table:
    0 0 → 1
    0 1 → 1
    1 0 → 1
    1 1 → 0
    """
    Y = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        if X[i, 0] > 1e-8 and X[i, 1] > 1e-8:
            Y[i] = off_cutoff
        else:
            Y[i] = on_cutoff
    return Y


def get_gate_function(gate_name):
    """
    Return the appropriate gate function based on name

    Parameters:
    -----------
    gate_name : str
        Name of the gate ('OR', 'AND', 'NOR', 'NAND')

    Returns:
    --------
    function : Gate function
    """
    gate_functions = {
        'OR': generate_OR,
        'NOR': generate_NOR,
        'AND': generate_AND,
        'NAND': generate_NAND
    }

    if gate_name not in gate_functions:
        raise ValueError(f"Unknown gate: {gate_name}. Available gates: {list(gate_functions.keys())}")

    return gate_functions[gate_name]
