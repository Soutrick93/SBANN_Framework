# ==============================================================================
# CONFIG.PY - Module 2: Binary Classifier, 4 Inputs (0-9)
# ==============================================================================
# Same diffusion geometry and operating window as Module 1, with two
# module-specific points:
#
#  * Input encoding is separate from the output targets. The 4 binary input
#    bits are encoded at input_off=1e-10 / input_on=1e-6 M, inside the
#    operating window, so both bit levels sit on the graded part of the Hill
#    response. on_cutoff/off_cutoff are the OUTPUT (reporter) target levels
#    only.
#
#  * Prime vs parity. 'Prime' is a true primality test and 'Parity' is an
#    odd/even test; see data_generator.py. They are distinct targets.
#
#  * K and n are GA-optimised within the operating window.
# ==============================================================================

class Config:
    """Configuration settings for 4-input binary classifier."""

    NETWORK = {
        'num_hidden_layers': 1,
        'optimize_act_params': True,      # GA now optimises K, n
    }

    # 'Prime' is now true primality; 'Parity' is the honest name for
    # the original odd/even behaviour.
    AVAILABLE_OPERATIONS = ['Prime', 'Parity', 'PerfectPower', 'Vowel']

    DATA_PARAMS = {
        'ndata': 10,                      # the integers 0-9
        'ntest': 10,
    }

    NN_PARAMS = {
        # OUTPUT (reporter) target levels
        'on_cutoff': 10 ** 6.13,
        'off_cutoff': 10 ** 2.57,

        # INPUT encoding levels (AHL molar, inside operating window)
        'input_on': 1e-6,
        'input_off': 1e-10,

        # High-pass activation (output axis fixed; K init inside window)
        'hp_ymin': 2.57,
        'hp_ymax': 6.13,
        'hp_K': 1e-8,
        'hp_n': 2.0,

        # Low-pass activation
        'lp_ymin': 3.05,
        'lp_ymax': 5.37,
        'lp_K': 1e-7,
        'lp_n': 2.0,

        # GA search ranges for K (log10 molar) and n (integer)
        'hp_K_range': [-9.0, -6.5],
        'hp_n_range': [2, 6],
        'lp_K_range': [-9.0, -6.5],
        'lp_n_range': [2, 6],

        # Inter-layer rescaling target = operating window
        'rescale_min': 1e-10,
        'rescale_max': 1e-6,

        'activation_functions': ['HP', 'LP'],
    }

    GA_PARAMS = {
        'ngen': 10,
        'npop': 50000,
        'mutation_prob': 0.2,
        'pop_cut_ratio': 0.5,
        'min_hidden1_size': 1,
        'max_hidden1_size': 2,
        'recombination_ratio': 1 / 5,
        'output_mutation_prob': 0.05,
        'act_param_mutation_prob': 0.05,
        'act_param_K_log_step': 0.15,
    }

    # 1 unit = 1e-4 m = 0.1 mm. Node box 25-200 units = 2.5-20 mm.
    SPATIAL_PARAMS = {
        'diff_coefficient': 5e-10,
        'time_step': 32000,               # (~8.9 h)
        'spatial_scale': 1e-4,

        'min_distance': 25,               # 25 units = 2.5 mm

        'input_nodes_x_range': (25, 200),
        'input_nodes_y_range': (25, 200),
        'hidden_nodes_x_range': (25, 200),
        'hidden_nodes_y_range': (25, 200),
        'output_node_x_range': (230, 230),
        'output_node_y_range': (115, 115),

        'new_node_x_range': (25, 200),
        'new_node_y_range': (25, 200),
    }

    OUTPUT_PARAMS = {
        'base_filename': 'binary_classifier',
        'save_top_n': 10,
    }

    def print_config_summary(self):
        print("\n" + "=" * 70)
        print("CONFIGURATION SUMMARY  (Module 2: Binary Classifier)")
        print("=" * 70)
        print(f"Network: {self.NETWORK['num_hidden_layers']} hidden layer(s)")
        print(f"Optimize activation params (K,n): {self.NETWORK['optimize_act_params']}")
        print(f"Available operations: {', '.join(self.AVAILABLE_OPERATIONS)}")
        print(f"Input encoding (M): off={self.NN_PARAMS['input_off']}, on={self.NN_PARAMS['input_on']}")
        print(f"D={self.SPATIAL_PARAMS['diff_coefficient']} m^2/s, "
              f"t={self.SPATIAL_PARAMS['time_step']} s "
              f"({self.SPATIAL_PARAMS['time_step']/3600:.1f} h)")
        print(f"Generations: {self.GA_PARAMS['ngen']}, Population: {self.GA_PARAMS['npop']}")
        print("=" * 70 + "\n")
