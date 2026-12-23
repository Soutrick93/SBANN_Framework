# ==============================================================================
# CONFIG.PY - Module 1: Logic Gates (2 Inputs)
# ==============================================================================
# DIFFUSION GEOMETRY AND OPERATING WINDOW
#
#  * Diffusion geometry. D=5e-10 m^2/s (realistic AHL aqueous diffusion),
#    t=3.2e4 s (~8.9 h, a standard plate assay), spatial_scale=1e-4 m/unit,
#    colonies spanning 2.5-20 mm. This gives 2*sqrt(Dt)=8 mm and colony
#    separations of z=0.31-2.2 diffusion lengths, so the weight
#    w = erfc(dx/2sqrt(Dt)) * erfc(dy/2sqrt(Dt)) is GRADED in ~[4e-6, 0.43]
#    (no numerical-floor collapse) with every colony >= 2.5 mm apart.
#
#  * Operating concentration window. Inputs and inter-layer signals live in
#    1e-10 .. 1e-6 M, and the Hill K is searched inside that window, so the
#    activation switches over the range the data occupy.
#
#  * K and n are GA-optimised (optimize_act_params=True) within the operating
#    window; ymin/ymax (the log-reporter output levels) are kept fixed.
# ==============================================================================

class Config:
    """Configuration settings for 2-input logic gate optimization."""

    # ------------------------------------------------------------------ network
    NETWORK = {
        'num_hidden_layers': 1,
        'optimize_act_params': True,      # GA optimises K, n
    }

    AVAILABLE_GATES = ['OR', 'NOR', 'AND', 'NAND']

    # ------------------------------------------------------------ data params
    DATA_PARAMS = {
        'default_ndata': 2000,            # Training data points
        'default_ntest': 10000,           # Test data points
        # inputs confined to the operating window (log10 molar).
        'input_range': (-10, -6),         # 1e-10 .. 1e-6 M
        'input_threshold': 1e-8,          # midpoint: 0 vs 1 decision level
    }

    # --------------------------------------------------------- NN parameters
    NN_PARAMS = {
        # Output classification thresholds (reporter / fluorescence axis)
        'on_cutoff': 10 ** 6.13,          # HIGH output target
        'off_cutoff': 10 ** 2.57,         # LOW output target

        # High-pass (HP) activation - OUTPUT axis (log-reporter) kept fixed
        'hp_ymin': 2.57,
        'hp_ymax': 6.13,
        'hp_K': 1e-8,                     # init, inside window
        'hp_n': 2.0,

        # Low-pass (LP) activation
        'lp_ymin': 3.05,
        'lp_ymax': 5.37,
        'lp_K': 1e-7,                     # init, inside window
        'lp_n': 2.0,

        # GA search ranges for K (log10 molar) and n (integer) - inside window
        'hp_K_range': [-9.0, -6.5],
        'hp_n_range': [2, 6],
        'lp_K_range': [-9.0, -6.5],
        'lp_n_range': [2, 6],

        # Inter-layer rescaling target = operating AHL window
        'rescale_min': 1e-10,
        'rescale_max': 1e-6,

        'activation_functions': ['HP', 'LP'],
    }

    # ------------------------------------------------------- GA parameters
    GA_PARAMS = {
        'ngen': 20,
        'npop': 25000,
        'mutation_prob': 0.2,
        'pop_cut_ratio': 0.5,
        'min_hidden1_size': 1,
        'max_hidden1_size': 2,
        'recombination_ratio': 1 / 5,
        'output_mutation_prob': 0.05,
        'act_param_mutation_prob': 0.05,
        'act_param_K_log_step': 0.15,     # log-space K mutation step
    }

    # --------------------------------------------------- spatial parameters
    # Units: positions are in "units"; spatial_scale converts to metres.
    # 1 unit = 1e-4 m = 0.1 mm.  Node box 25-200 units = 2.5-20 mm.
    SPATIAL_PARAMS = {
        'diff_coefficient': 5e-10,        # (m^2/s)
        'time_step': 32000,               # (s) ~ 8.9 h
        'spatial_scale': 1e-4,            # (m/unit) -> 1 unit = 0.1 mm

        'min_distance': 25,               # 25 units = 2.5 mm

        'input_nodes_x_range': (25, 200),
        'input_nodes_y_range': (25, 200),
        'hidden_nodes_x_range': (25, 200),
        'hidden_nodes_y_range': (25, 200),
        'output_node_x_range': (230, 230),   # fixed, >= min_distance beyond box
        'output_node_y_range': (115, 115),

        'new_node_x_range': (25, 200),
        'new_node_y_range': (25, 200),
    }

    OUTPUT_PARAMS = {
        'base_filename': 'logic_gate',
        'save_top_n': 10,
    }

    ANALYSIS_PARAMS = {
        # truth-table probe levels inside the operating window
        'test_inputs': [
            [1e-10, 1e-10],   # 0, 0
            [1e-6,  1e-10],   # 1, 0
            [1e-10, 1e-6],    # 0, 1
            [1e-6,  1e-6],    # 1, 1
        ]
    }

    def print_config_summary(self):
        print("\n" + "=" * 70)
        print("CONFIGURATION SUMMARY  (Module 1: Logic Gates)")
        print("=" * 70)
        print(f"Network: {self.NETWORK['num_hidden_layers']} hidden layer(s)")
        print(f"Optimize activation params (K,n): {self.NETWORK['optimize_act_params']}")
        print(f"Available gates: {', '.join(self.AVAILABLE_GATES)}")
        print(f"Input window (log10 M): {self.DATA_PARAMS['input_range']}")
        print(f"D={self.SPATIAL_PARAMS['diff_coefficient']} m^2/s, "
              f"t={self.SPATIAL_PARAMS['time_step']} s "
              f"({self.SPATIAL_PARAMS['time_step']/3600:.1f} h)")
        print(f"2*sqrt(Dt) = "
              f"{2*(self.SPATIAL_PARAMS['diff_coefficient']*self.SPATIAL_PARAMS['time_step'])**0.5*1e3:.1f} mm")
        print(f"Min colony spacing: "
              f"{self.SPATIAL_PARAMS['min_distance']*self.SPATIAL_PARAMS['spatial_scale']*1e3:.1f} mm")
        print(f"Generations: {self.GA_PARAMS['ngen']}, Population: {self.GA_PARAMS['npop']}")
        print("=" * 70 + "\n")
