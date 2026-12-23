# ==============================================================================
# LOSS.PY - Loss Function (Common for all modules)
# ==============================================================================
# Root Mean Squared Logarithmic Error (RMSLE)
# Works with any network configuration (1 or 2 hidden layers, variable inputs)
#
#   RMSLE = sqrt( mean( (log(1+Yhat) - log(1+Y))**2 ) ).
#   Because sqrt() is monotonic, it does not change the location of the GA
#   optimum, only the reported loss value. Set RETURN_RMSLE = False to use the
#   Mean Squared Logarithmic Error (MSLE) instead (no outer square root).
# ==============================================================================

import numpy as np

# Toggle: True  -> RMSLE (outer square root applied).
#         False -> MSLE  (no outer square root).
RETURN_RMSLE = True


def loss_fn(X, Y, weights, network, ndata, num_inputs, hidden_layer_sizes):
    """
    Calculate RMSLE loss for the network.

    RMSLE = sqrt( mean( (log(1 + Yhat) - log(1 + Y))**2 ) )

    Parameters
    ----------
    X : array (ndata, num_inputs)      Input data
    Y : array (ndata,)                 Target outputs
    weights : array                    Flattened weight array
    network : MLP                      Neural network instance
    ndata : int                        Number of data points
    num_inputs : int                   Number of inputs (2, 3, or 4)
    hidden_layer_sizes : list          [nHN1] or [nHN1, nHN2]

    Returns
    -------
    loss : float   Root mean squared logarithmic error (or MSLE if
                   RETURN_RMSLE is False).
    """
    Yhat = np.zeros_like(Y, dtype=float)
    weights = np.array(weights)

    num_hidden_layers = len(hidden_layer_sizes)

    if num_hidden_layers == 1:
        # Unpack weights: Input->Hidden1, Hidden1->Output
        nHN1 = hidden_layer_sizes[0]
        wH1 = weights[0:num_inputs * nHN1].reshape(nHN1, num_inputs)
        wO = weights[num_inputs * nHN1:]

        for i in range(ndata):
            Yhat[i] = network.forward(X[i, :], wH1, wO)

    elif num_hidden_layers == 2:
        # Unpack weights: Input->Hidden1, Hidden1->Hidden2, Hidden2->Output
        nHN1 = hidden_layer_sizes[0]
        nHN2 = hidden_layer_sizes[1]

        wH1 = weights[0:num_inputs * nHN1].reshape(nHN1, num_inputs)
        wH2 = weights[num_inputs * nHN1:num_inputs * nHN1 + nHN1 * nHN2].reshape(nHN2, nHN1)
        wO = weights[num_inputs * nHN1 + nHN1 * nHN2:]

        for i in range(ndata):
            Yhat[i] = network.forward(X[i, :], wH1, wH2, wO)

    # Clipping for numerical stability (log(1+.) requires argument > 0)
    eps = 1e-8
    Yhat_clipped = np.clip(Yhat, -1 + eps, None)
    Y_clipped = np.clip(Y, -1 + eps, None)

    msle = ((np.log(1 + Yhat_clipped) - np.log(1 + Y_clipped)) ** 2).mean()

    if RETURN_RMSLE:
        return np.sqrt(msle)   # <-- restored outer sqrt => true RMSLE
    return msle
