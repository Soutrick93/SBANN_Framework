# ==============================================================================
# CONFIG_XOR.PY - Module 1 (add-on): config for XOR / XNOR gates (2 inputs)
# ==============================================================================
# Standalone, self-contained config for the non-monotonic gates XOR and XNOR.
# Used by run_xor.py. It is a copy of config.py with the SAME physics, diffusion
# geometry and operating window, so XOR/XNOR runs are directly comparable to the
# AND/OR/NOR/NAND runs. Only the gate-specific items differ:
#
#   * AVAILABLE_GATES  = ['XOR', 'XNOR']
#   * hidden layer size range = 2-4 colonies (XOR needs at least TWO hidden
#     colonies: one HP acting OR-like and one LP acting NAND-like, feeding an
#     output colony that does the AND). The stock config allows only 1-2.
#
# WHY XOR WORKS WITHOUT NEGATIVE WEIGHTS
#   XOR is non-monotonic, so an all-positive-weight, all-increasing network
#   cannot do it. The LP (low-pass) activation is DECREASING and acts as an
#   inverter, which is the functional stand-in for inhibition. Then
#       XOR  = (A OR B) AND NOT(A AND B)
#       XNOR = NOT(XOR) = (A AND B) OR (A NOR B)
#   All weights stay positive throughout.
#
# OPTIONAL: TWO HIDDEN LAYERS (fallback only)
#   One hidden layer is the intended, cleaner design. If XOR will not separate,
#   set num_hidden_layers = 2 in NETWORK below and the min/max_hidden2_size keys
#   in GA_PARAMS are already present for that path.
# ==============================================================================

class Config:
    """Configuration for 2-input XOR / XNOR optimization (standalone)."""

    # ------------------------------------------------------------------ network
    # NOTE: keep num_hidden_layers = 1 for this module. mlp.py ties the output
    # scale to the layer count: 1 hidden layer uses the log-reporter scale
    # (output = 10^(...), the correct scale for logic gates), while 2 hidden
    # layers switch to the disease module's LINEAR scale, where the HP output
    # tops out at ymax (~6.13) instead of 10^6.13. With targets at 10^2.57 and
    # 10^6.13 that scale mismatch pins the loss at ~9 and it cannot reduce. So
    # 2 layers would need a shared-file (mlp.py) change, not just this config.
    NETWORK = {
        'num_hidden_layers': 1,           # 1 hidden layer (required here, see note)
        'optimize_act_params': True,      # GA optimises K, n
    }

    AVAILABLE_GATES = ['XOR', 'XNOR']

    # ------------------------------------------------------------ data params
    DATA_PARAMS = {
        'default_ndata': 2000,            # Training data points
        'default_ntest': 10000,           # Test data points
        'input_range': (-10, -6),         # 1e-10 .. 1e-6 M (operating window)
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
        'hp_K': 1e-8,
        'hp_n': 2.0,

        # Low-pass (LP) activation (the inverting unit XOR relies on)
        'lp_ymin': 3.05,
        'lp_ymax': 5.37,
        'lp_K': 1e-7,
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
        'ngen': 10,
        'npop': 25000,
        'mutation_prob': 0.2,
        'pop_cut_ratio': 0.5,

        # XOR needs >= 2 hidden colonies; allow 2-4 for search headroom.
        'min_hidden1_size': 2,
        'max_hidden1_size': 4,

        # Only used if num_hidden_layers is set to 2 (fallback path).
        'min_hidden2_size': 1,
        'max_hidden2_size': 3,

        'recombination_ratio': 1 / 5,
        'output_mutation_prob': 0.05,
        'act_param_mutation_prob': 0.05,
        'act_param_K_log_step': 0.15,

        # Annealed position-mutation step (read by GA.py). Start ~12
        # units (~1.2 mm) for broad geometric search, end ~3 units for fine
        # refinement. Set both to 2 to reproduce the original fixed step.
        'pos_mut_scale_start': 12.0,
        'pos_mut_scale_end': 3.0,
    }

    # --------------------------------------------------- spatial parameters
    # 1 unit = 1e-4 m = 0.1 mm. Node box 25-200 units = 2.5-20 mm.
    SPATIAL_PARAMS = {
        'diff_coefficient': 5e-10,        # m^2/s
        'time_step': 32000,               # s (~8.9 h)
        'spatial_scale': 1e-4,            # m/unit -> 1 unit = 0.1 mm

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
        'base_filename': 'logic_gate',    # keep standard names for plot toolkit
        'save_top_n': 10,
    }

    ANALYSIS_PARAMS = {
        'test_inputs': [
            [1e-10, 1e-10],   # 0, 0
            [1e-6,  1e-10],   # 1, 0
            [1e-10, 1e-6],    # 0, 1
            [1e-6,  1e-6],    # 1, 1
        ]
    }

    def print_config_summary(self):
        print("\n" + "=" * 70)
        print("CONFIGURATION SUMMARY  (Module 1 add-on: XOR / XNOR)")
        print("=" * 70)
        print(f"Network: {self.NETWORK['num_hidden_layers']} hidden layer(s)")
        print(f"Optimize activation params (K,n): {self.NETWORK['optimize_act_params']}")
        print(f"Available gates: {', '.join(self.AVAILABLE_GATES)}")
        print(f"Hidden layer size range: "
              f"{self.GA_PARAMS['min_hidden1_size']}-{self.GA_PARAMS['max_hidden1_size']}")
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
