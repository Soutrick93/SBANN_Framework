# ==============================================================================
# MLP.PY - Multi-Layer Perceptron (Common for all modules)
# ==============================================================================
# Flexible neural network that handles:
# - Variable number of inputs (2, 3, or 4)
# - 1 or 2 hidden layers
# - Optimizable or fixed activation parameters
#
# ------------------------------------------------------------------------------
# Activation axes and inter-layer rescaling
# ------------------------------------------------------------------------------
# * ACTIVATION AXES. Each colony implements a Hill response. The parameters
#   K (half-saturation) and n (Hill coefficient) act on the INPUT axis, i.e.
#   on the incoming AHL-equivalent concentration x that reaches the colony:
#
#       HP (high-pass):  raw = x**n / (K**n + x**n)
#       LP (low-pass):   raw = K**n / (K**n + x**n)
#
#   ymin and ymax act on the OUTPUT axis (reporter level). For the log-scale
#   modules (1 & 2) the colony output is 10**(ymin + (ymax-ymin)*raw); for the
#   linear-scale module (3) it is simply ymin + (ymax-ymin)*raw with
#   ymin=0, ymax=1. So K, n are in concentration units and ymin, ymax in
#   (log-)reporter units -- they are not interchangeable.
#
# * RESCALING BETWEEN LAYERS. A colony's reporter output is not in the same
#   units as the AHL concentration the next layer reads, so it is mapped back
#   onto an AHL-equivalent concentration by a single affine rescaling (see
#   _rescale_output). The source/target ranges are stated in each config.py.
# ==============================================================================

import numpy as np


class MLP:
    """
    Multi-layer perceptron with flexible architecture.

    Architecture:
    - Inputs → Hidden1 → (Hidden2) → Output
    - Hidden2 is optional (only for 2-layer networks)

    Supports:
    - 2, 3, or 4 input nodes
    - 1 or 2 hidden layers (1-4 nodes each)
    - High-pass (HP) and Low-pass (LP) activation functions
    - Optimizable or fixed activation parameters
    """

    def __init__(self, num_inputs, hidden_layers, output_node, config, act_func_params=None):
        """
        Initialize MLP network.

        Parameters:
        -----------
        num_inputs : int
            Number of input nodes (2, 3, or 4)
        hidden_layers : list or list of lists
            - 1 hidden layer: ['HP', 'LP', 'HP']
            - 2 hidden layers: [['HP', 'LP'], ['LP', 'HP']]
        output_node : str
            Activation function for output node ('HP' or 'LP')
        config : Config
            Configuration object with NN parameters
        act_func_params : list or None
            [KH, nH, KL, nL] if optimizing, None to use config defaults
        """
        self.num_inputs = num_inputs
        self.config = config

        # Determine if 1 or 2 hidden layers
        if isinstance(hidden_layers[0], list):
            # 2 hidden layers
            self.num_hidden_layers = 2
            self.hidden1 = hidden_layers[0]
            self.hidden2 = hidden_layers[1]
            self.nhidden1 = len(self.hidden1)
            self.nhidden2 = len(self.hidden2)
        else:
            # 1 hidden layer
            self.num_hidden_layers = 1
            self.hidden1 = hidden_layers
            self.hidden2 = None
            self.nhidden1 = len(self.hidden1)
            self.nhidden2 = 0

        self.output_node = output_node

        # Setup activation function parameters
        if act_func_params is not None:
            # Use provided (optimized) parameters
            self.act_func_params = list(act_func_params)
        else:
            # Use config defaults
            self.act_func_params = [
                config.NN_PARAMS['hp_K'],
                config.NN_PARAMS['hp_n'],
                config.NN_PARAMS['lp_K'],
                config.NN_PARAMS['lp_n']
            ]

        # Get ymin and ymax from config
        hp_ymin_config = config.NN_PARAMS['hp_ymin']
        hp_ymax_config = config.NN_PARAMS['hp_ymax']
        lp_ymin_config = config.NN_PARAMS['lp_ymin']
        lp_ymax_config = config.NN_PARAMS['lp_ymax']

        # Determine scale based on number of hidden layers
        # Module 1 & 2: 1 hidden layer -> log scale (use 10^)
        # Module 3: 2 hidden layers -> linear scale (no 10^)
        if self.num_hidden_layers == 1:
            # Module 1 & 2: Log scale
            # ymin/ymax are log10 values (e.g., 2.57, 6.13)
            # Activation output: 10^(ymin + (ymax-ymin) * raw_hill)
            # For rescaling: src_min = 10^ymin, src_max = 10^ymax
            self.use_log_scale = True
            self.hp_ymin = hp_ymin_config
            self.hp_ymax = hp_ymax_config
            self.lp_ymin = lp_ymin_config
            self.lp_ymax = lp_ymax_config
            self.hp_src_min = 10 ** hp_ymin_config
            self.hp_src_max = 10 ** hp_ymax_config
            self.lp_src_min = 10 ** lp_ymin_config
            self.lp_src_max = 10 ** lp_ymax_config
        else:
            # Module 3: Linear scale
            # ymin=0, ymax=1 for BOTH HP and LP
            # Activation output: ymin + (ymax-ymin) * raw_hill = raw_hill
            # For rescaling: src_min = 0, src_max = 1 (for both HP and LP)
            self.use_log_scale = False
            self.hp_ymin = hp_ymin_config  # 0
            self.hp_ymax = hp_ymax_config  # 1
            self.lp_ymin = lp_ymin_config  # 0
            self.lp_ymax = lp_ymax_config  # 1
            self.hp_src_min = hp_ymin_config  # 0
            self.hp_src_max = hp_ymax_config  # 1
            self.lp_src_min = lp_ymin_config  # 0
            self.lp_src_max = lp_ymax_config  # 1

        # Setup activation functions for hidden layer 1
        self.nodes1 = []
        for node_type in self.hidden1:
            if node_type == 'HP':
                self.nodes1.append(self._response_hp)
            else:
                self.nodes1.append(self._response_lp)

        # Setup activation functions for hidden layer 2 (if exists)
        if self.num_hidden_layers == 2:
            self.nodes2 = []
            for node_type in self.hidden2:
                if node_type == 'HP':
                    self.nodes2.append(self._response_hp)
                else:
                    self.nodes2.append(self._response_lp)

    def _response_hp(self, x):
        """
        High-pass activation function.

        Module 1 & 2: 10^(ymin + (ymax-ymin) * (x^nH) / (KH^nH + x^nH))
        Module 3: ymin + (ymax-ymin) * (x^nH) / (KH^nH + x^nH)

        Parameters:
        -----------
        x : float
            Input value

        Returns:
        --------
        float : Activated output
        """
        KH, nH = self.act_func_params[0], self.act_func_params[1]
        x = np.clip(x, 0, None)  # Ensure non-negative
        # Raw Hill equation output [0, 1]
        raw_hill = (x**nH) / (KH**nH + x**nH)
        # Apply ymin and ymax scaling
        scaled = self.hp_ymin + (self.hp_ymax - self.hp_ymin) * raw_hill
        # Ensure real output
        if isinstance(scaled, complex):
            scaled = scaled.real
        # Apply 10^ for log scale (Module 1 & 2) or return directly (Module 3)
        if self.use_log_scale:
            out = 10 ** scaled
            if isinstance(out, complex):
                out = out.real
            return out
        else:
            return scaled

    def _response_lp(self, x):
        """
        Low-pass activation function.

        Module 1 & 2: 10^(ymin + (ymax-ymin) * (KL^nL) / (KL^nL + x^nL))
        Module 3: ymin + (ymax-ymin) * (KL^nL) / (KL^nL + x^nL)

        Parameters:
        -----------
        x : float
            Input value

        Returns:
        --------
        float : Activated output
        """
        KL, nL = self.act_func_params[2], self.act_func_params[3]
        x = np.clip(x, 0, None)  # Ensure non-negative
        # Raw Hill equation output [0, 1]
        raw_hill = (KL**nL) / (KL**nL + x**nL)
        # Apply ymin and ymax scaling
        scaled = self.lp_ymin + (self.lp_ymax - self.lp_ymin) * raw_hill
        # Ensure real output
        if isinstance(scaled, complex):
            scaled = scaled.real
        # Apply 10^ for log scale (Module 1 & 2) or return directly (Module 3)
        if self.use_log_scale:
            out = 10 ** scaled
            if isinstance(out, complex):
                out = out.real
            return out
        else:
            return scaled

    def _rescale_output(self, x, node_type):
        """
        Rescale a colony's reporter output onto an AHL-equivalent concentration
        for the next layer.

        Affine map from the colony's output range [src_min, src_max] to the
        operating concentration window [rescale_min, rescale_max]:

            x_next = rescale_min
                     + (x - src_min) * (rescale_max - rescale_min)
                                       / (src_max - src_min)

        Module 1 & 2 (log scale): src range is [10**ymin, 10**ymax], and it
            differs for HP vs LP nodes (their ymin/ymax differ).
        Module 3 (linear scale): src range is [0, 1] for both HP and LP.

        [rescale_min, rescale_max] is the operating AHL window and is set in
        each config.py (value: 1e-10 to 1e-6 M; see README design rule).

        Parameters:
        -----------
        x : float
            Hidden layer activation output
        node_type : str
            'HP' or 'LP'

        Returns:
        --------
        float : Rescaled output [rescale_min, rescale_max]
        """
        rescale_min = self.config.NN_PARAMS['rescale_min']
        rescale_max = self.config.NN_PARAMS['rescale_max']

        # Get source range based on node type
        if node_type == 'HP':
            src_min = self.hp_src_min
            src_max = self.hp_src_max
        else:  # LP
            src_min = self.lp_src_min
            src_max = self.lp_src_max

        # Unified rescaling formula
        return rescale_min + (x - src_min) * (rescale_max - rescale_min) / (src_max - src_min)

    def forward(self, inputs, *weight_matrices):
        """
        Forward pass through the network.

        Parameters:
        -----------
        inputs : array
            Input vector of size num_inputs
        weight_matrices : variable number of arrays
            - 1 hidden layer: forward(inputs, wH1, wO)
            - 2 hidden layers: forward(inputs, wH1, wH2, wO)

        Returns:
        --------
        output : float
            Network output value

        Example:
        --------
        # 1 hidden layer
        output = network.forward([0.1, 0.2], wH1, wO)

        # 2 hidden layers
        output = network.forward([0.1, 0.2, 0.3], wH1, wH2, wO)
        """
        if self.num_hidden_layers == 1:
            return self._forward_1_layer(inputs, *weight_matrices)
        else:
            return self._forward_2_layers(inputs, *weight_matrices)

    def _forward_1_layer(self, inputs, wH1, wO):
        """
        Forward pass with 1 hidden layer.

        Architecture: Inputs → Hidden1 → Output

        Parameters:
        -----------
        inputs : array
            Input vector (size: num_inputs)
        wH1 : array
            Input to Hidden1 weights (shape: nhidden1 × num_inputs)
        wO : array
            Hidden1 to Output weights (shape: nhidden1)

        Returns:
        --------
        output : float
            Network output
        """
        # Input layer
        activations_input = np.array(inputs)

        # Hidden layer 1
        activations_h1 = np.zeros(self.nhidden1)
        for i in range(self.nhidden1):
            # Weighted sum of all inputs
            weighted_sum = np.dot(wH1[i, :], activations_input)
            # Apply activation
            activations_h1[i] = self.nodes1[i](weighted_sum)
            # Rescale for next layer
            node_type = self.hidden1[i]
            activations_h1[i] = self._rescale_output(activations_h1[i], node_type)

        # Output layer
        if self.output_node == 'HP':
            output = self._response_hp(np.dot(wO, activations_h1))
        else:
            output = self._response_lp(np.dot(wO, activations_h1))

        return output

    def _forward_2_layers(self, inputs, wH1, wH2, wO):
        """
        Forward pass with 2 hidden layers.

        Architecture: Inputs → Hidden1 → Hidden2 → Output

        Parameters:
        -----------
        inputs : array
            Input vector (size: num_inputs)
        wH1 : array
            Input to Hidden1 weights (shape: nhidden1 × num_inputs)
        wH2 : array
            Hidden1 to Hidden2 weights (shape: nhidden2 × nhidden1)
        wO : array
            Hidden2 to Output weights (shape: nhidden2)

        Returns:
        --------
        output : float
            Network output
        """
        # Input layer
        activations_input = np.array(inputs)

        # Hidden layer 1
        activations_h1 = np.zeros(self.nhidden1)
        for i in range(self.nhidden1):
            # Weighted sum of all inputs
            weighted_sum = np.dot(wH1[i, :], activations_input)
            # Apply activation
            activations_h1[i] = self.nodes1[i](weighted_sum)
            # Rescale for next layer
            node_type = self.hidden1[i]
            activations_h1[i] = self._rescale_output(activations_h1[i], node_type)

        # Hidden layer 2
        activations_h2 = np.zeros(self.nhidden2)
        for i in range(self.nhidden2):
            # Weighted sum of hidden1 outputs
            weighted_sum = np.dot(wH2[i, :], activations_h1)
            # Apply activation
            activations_h2[i] = self.nodes2[i](weighted_sum)
            # Rescale for next layer
            node_type = self.hidden2[i]
            activations_h2[i] = self._rescale_output(activations_h2[i], node_type)

        # Output layer
        if self.output_node == 'HP':
            output = self._response_hp(np.dot(wO, activations_h2))
        else:
            output = self._response_lp(np.dot(wO, activations_h2))

        return output

    def get_architecture_summary(self):
        """
        Get a summary of the network architecture.

        Returns:
        --------
        summary : dict
            Dictionary containing network structure information

        Example:
        --------
        >>> network = MLP(2, ['HP', 'LP'], 'HP', config)
        >>> print(network.get_architecture_summary())
        {
            'num_inputs': 2,
            'num_hidden_layers': 1,
            'hidden1': ['HP', 'LP'],
            'hidden2': None,
            'output': 'HP',
            'total_params': 6  # (2*2 + 2)
        }
        """
        if self.num_hidden_layers == 1:
            total_params = self.num_inputs * self.nhidden1 + self.nhidden1
        else:
            total_params = (self.num_inputs * self.nhidden1 +
                          self.nhidden1 * self.nhidden2 +
                          self.nhidden2)

        return {
            'num_inputs': self.num_inputs,
            'num_hidden_layers': self.num_hidden_layers,
            'hidden1': self.hidden1,
            'hidden1_size': self.nhidden1,
            'hidden2': self.hidden2,
            'hidden2_size': self.nhidden2,
            'output': self.output_node,
            'total_weights': total_params,
            'act_func_params': self.act_func_params
        }

    def __repr__(self):
        """String representation of the network."""
        if self.num_hidden_layers == 1:
            return f"MLP({self.num_inputs} → {self.nhidden1} → 1)"
        else:
            return f"MLP({self.num_inputs} → {self.nhidden1} → {self.nhidden2} → 1)"
