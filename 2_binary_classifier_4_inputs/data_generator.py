# ==============================================================================
# DATA_GENERATOR.PY - Binary Classification for 0-9
# ==============================================================================
# NOTES
# -----
# (1) Two distinct targets are provided:
#         generate_Prime  -> primality test (positives in 0-9: 2,3,5,7)
#         generate_Parity -> odd/even test (positives in 0-9: 1,3,5,7,9)
#
# (2) Input encoding is separate from the output targets. The input bit
#     levels (input_on / input_off, in the operating AHL window) are passed to
#     create_binary_input_matrix, while the output class targets
#     (on_cutoff / off_cutoff, reporter levels) are passed to the label
#     generators. They are different physical axes and do not share values.
# ==============================================================================

import numpy as np


def create_binary_input_matrix(ndata, input_on, input_off):
    """
    Create the input matrix: 4 binary inputs for the integers 0..ndata-1.

    Each integer is written as a 4-bit binary number; bit=1 is encoded as the
    AHL concentration `input_on`, bit=0 as `input_off` (both in the operating
    window, e.g. 1e-6 / 1e-10 M).

    Example (input_on=1e-6, input_off=1e-10):
        0 -> 0000 -> [1e-10, 1e-10, 1e-10, 1e-10]
        9 -> 1001 -> [1e-6,  1e-10, 1e-10, 1e-6 ]
    """
    X2 = np.arange(ndata)                                  # [0,1,...,ndata-1]
    bits = np.array([[int(b) for b in bin(x)[2:].zfill(4)] for x in X2])
    X = np.where(bits == 0, input_off, input_on)
    return X, X2


def generate_Prime(X2, on_cutoff, off_cutoff):
    """
    Prime classifier.

    Positive class = the number is prime. For 0..9 the primes are 2, 3, 5, 7.
    Output target is on_cutoff for primes, off_cutoff otherwise.
    """
    def is_prime(n):
        n = int(n)
        if n < 2:
            return False
        for d in range(2, int(n ** 0.5) + 1):
            if n % d == 0:
                return False
        return True

    Y = np.zeros(len(X2))
    for ii in range(len(X2)):
        Y[ii] = on_cutoff if is_prime(X2[ii]) else off_cutoff
    return Y


def generate_Parity(X2, on_cutoff, off_cutoff):
    """
    Odd/even (parity) classifier - this is the ORIGINAL generate_Prime
    behaviour, renamed honestly. Positive class = odd number.
    """
    Y = np.zeros(len(X2))
    for ii in range(len(X2)):
        Y[ii] = on_cutoff if (X2[ii] % 2 != 0) else off_cutoff
    return Y


def generate_PerfectPower(X2, on_cutoff, off_cutoff):
    """Perfect-power classifier (positives in 0-9: 1,4,8,9)."""
    def is_perfect_power(n):
        n = int(n)
        if n < 2:
            return False
        for b in range(2, int(np.log2(n)) + 1):
            a = int(round(n ** (1 / b)))
            if a ** b == n:
                return True
        return False

    Y = np.zeros(len(X2))
    for ii in range(len(X2)):
        Y[ii] = on_cutoff if is_perfect_power(X2[ii]) else off_cutoff
    return Y


def generate_Vowel(X2, on_cutoff, off_cutoff):
    """Vowel classifier: 0->A, 4->E, 8->I are vowels."""
    vowels = [0, 4, 8]
    Y = np.zeros(len(X2))
    for ii in range(len(X2)):
        Y[ii] = on_cutoff if (X2[ii] in vowels) else off_cutoff
    return Y


def get_operation_function(operation_name):
    """Return the label-generator function for an operation name."""
    operations = {
        'Prime': generate_Prime,
        'Parity': generate_Parity,
        'PerfectPower': generate_PerfectPower,
        'Vowel': generate_Vowel,
    }
    if operation_name not in operations:
        raise ValueError(f"Unknown operation: {operation_name}. "
                         f"Available: {list(operations.keys())}")
    return operations[operation_name]
