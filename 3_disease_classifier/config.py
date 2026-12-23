# ==============================================================================
# CONFIG.PY - Module 3: KIRC Disease Classifier (3 Inputs)
# ==============================================================================
# Same diffusion geometry and operating window as Modules 1 & 2. This is the
# "real data" module: the 3 miRNA features
# are log-transformed, min-max normalised to [0,1] (in run.py) and then mapped
# into the operating AHL window [rescale_min, rescale_max]. The Hill K search
# is placed inside that same window so the activation switches across the data.
#
# Network: 3 inputs -> 2 hidden layers -> 1 output, linear-scale activation
# (ymin=0, ymax=1), with K and n GA-optimised within the operating window.
# ==============================================================================

class Config:
    """Configuration settings for KIRC disease classifier."""

    NETWORK = {
        'num_hidden_layers': 2,
        'optimize_act_params': True,
    }

    DATA_PARAMS = {
        'csv_file': 'KIRC_Data.csv',
        'features': ['miR-200c', 'miR-204', 'miR-887'],
        'target': 'Status',
        'test_size': 0.2,
        'random_state': 42,
        'n_folds': 5,                     # used by analysis/kfold_crossval_kirc.py
    }

    NN_PARAMS = {
        # Linear-scale activation (output axis 0..1 for both HP and LP)
        'hp_ymin': 0,
        'hp_ymax': 1,
        'hp_K': 1e-8,                     # init (inside window)
        'hp_n': 2.0,

        'lp_ymin': 0,
        'lp_ymax': 1,
        'lp_K': 1e-8,                     # init (inside window)
        'lp_n': 2.0,

        'hp_K_init': 1e-8,
        'hp_n_init': 2.0,
        'lp_K_init': 1e-8,
        'lp_n_init': 2.0,

        # GA search ranges sit inside the operating window
        'hp_K_range': [-9.0, -6.5],       # was [-7, -4]
        'hp_n_range': [2, 6],
        'lp_K_range': [-9.0, -6.5],       # was [-7, -4]
        'lp_n_range': [2, 6],

        # Operating window (inputs are rescaled into this range)
        'rescale_min': 1e-10,             # was 1e-9
        'rescale_max': 1e-6,              # was 1e-3

        'activation_functions': ['HP', 'LP'],
    }

    GA_PARAMS = {
        'ngen': 25,
        'npop': 50000,
        'mutation_prob': 0.2,
        'pop_cut_ratio': 0.5,
        'min_hidden1_size': 1,
        'max_hidden1_size': 2,
        'min_hidden2_size': 1,
        'max_hidden2_size': 2,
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
        'base_filename': 'kirc_classifier',
        'save_top_n': 10,
    }

    def print_config_summary(self):
        print("\n" + "=" * 70)
        print("CONFIGURATION SUMMARY  (Module 3: KIRC Classifier)")
        print("=" * 70)
        print(f"Network: {self.NETWORK['num_hidden_layers']} hidden layers")
        print(f"Optimize activation params (K,n): {self.NETWORK['optimize_act_params']}")
        print(f"Data file: {self.DATA_PARAMS['csv_file']}")
        print(f"Features: {', '.join(self.DATA_PARAMS['features'])}")
        print(f"Operating window (M): "
              f"{self.NN_PARAMS['rescale_min']} .. {self.NN_PARAMS['rescale_max']}")
        print(f"D={self.SPATIAL_PARAMS['diff_coefficient']} m^2/s, "
              f"t={self.SPATIAL_PARAMS['time_step']} s "
              f"({self.SPATIAL_PARAMS['time_step']/3600:.1f} h)")
        print(f"Generations: {self.GA_PARAMS['ngen']}, Population: {self.GA_PARAMS['npop']}")
        print("=" * 70 + "\n")
