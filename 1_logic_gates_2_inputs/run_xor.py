# ==============================================================================
# RUN_XOR.PY - Module 1 (add-on): XOR / XNOR logic gates (2 inputs)
# ==============================================================================
# Separate runner for the non-monotonic gates XOR and XNOR. It reuses every
# shared file unchanged (../GA.py, ../mlp.py, ../loss.py, ../weights.py,
# ../plot_style.py), reads its settings from the dedicated config_xor.py, and
# only adds the XOR / XNOR target-generating functions.
#
# WHY A SEPARATE RUNNER AND A LARGER HIDDEN LAYER
# -----------------------------------------------
# XOR is non-monotonic: raising input A switches the output ON when B is low but
# OFF when B is high. A network with only positive (attenuation) weights AND only
# increasing activations is monotone and can never do this. The escape in the
# SBANN scheme is the LP (low-pass) activation, which is DECREASING and therefore
# acts as an inverter. That inversion is the functional stand-in for inhibition,
# supplied by the activation rather than by a negative weight. XOR then factors
# into gates the paper already demonstrates:
#
#     XOR(A,B)  = (A OR B) AND NOT(A AND B) = (A OR B) AND (A NAND B)
#     XNOR(A,B) = NOT(XOR) = (A AND B) OR (A NOR B)
#
# So the minimal layout is TWO hidden colonies (one HP acting OR-like, one LP
# acting NAND-like) feeding an output colony that does AND. The stock logic
# config allows only 1-2 hidden nodes; here we allow 2-4 so the GA has room to
# find and refine that structure. All weights stay positive throughout.
#
# USAGE (run locally, same pattern as run.py):
#     python run_xor.py --all                # XOR and XNOR
#     python run_xor.py --gates XOR
#     python run_xor.py --gates XOR XNOR
#     python run_xor.py --config-summary
#
# Outputs use the standard logic_gate_* filenames, so the existing plotting
# toolkit (plot_logic.py) reads them with no changes:
#     python ../../plots/plot_logic.py --dir . --out figures   # adjust path
# ==============================================================================

import os
import sys
import numpy as np
from matplotlib import pyplot as plt
import argparse

# Shared modules (one directory up) - reused unchanged
sys.path.append('..')
from GA import run_genetic_algorithm
from mlp import MLP
from loss import loss_fn
from plot_style import apply_pub_style, plot_spatial_topology, save_pub

# Dedicated XOR/XNOR config (separate file, same physics as config.py)
from config_xor import Config

os.system('cls' if os.name == 'nt' else 'clear')
apply_pub_style()

config = Config()


# ==============================================================================
#                   XOR / XNOR TARGET FUNCTIONS
# ==============================================================================
# Same threshold convention as data_generator.py (input decision level 1e-8).

def generate_XOR(X, on_cutoff, off_cutoff):
    """
    XOR: HIGH when exactly one input is HIGH.
        0 0 -> 0 ;  0 1 -> 1 ;  1 0 -> 1 ;  1 1 -> 0
    """
    Y = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        a = X[i, 0] > 1e-8
        b = X[i, 1] > 1e-8
        Y[i] = on_cutoff if (a != b) else off_cutoff
    return Y


def generate_XNOR(X, on_cutoff, off_cutoff):
    """
    XNOR: HIGH when both inputs match (both LOW or both HIGH).
        0 0 -> 1 ;  0 1 -> 0 ;  1 0 -> 0 ;  1 1 -> 1
    """
    Y = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        a = X[i, 0] > 1e-8
        b = X[i, 1] > 1e-8
        Y[i] = on_cutoff if (a == b) else off_cutoff
    return Y


def get_gate_function(gate_name):
    gates = {'XOR': generate_XOR, 'XNOR': generate_XNOR}
    if gate_name not in gates:
        raise ValueError(f"Unknown gate: {gate_name}. Available: {list(gates.keys())}")
    return gates[gate_name]


# ==============================================================================
#                           CLI HELPERS
# ==============================================================================
def print_usage():
    print("\n" + "=" * 70)
    print("XOR / XNOR NEURAL NETWORK OPTIMIZER (2 INPUTS)")
    print("=" * 70)
    print(f"Available gates: {', '.join(config.AVAILABLE_GATES)}")
    print(f"Hidden layer size range: "
          f"{config.GA_PARAMS['min_hidden1_size']}-{config.GA_PARAMS['max_hidden1_size']}")
    print(f"Generations: {config.GA_PARAMS['ngen']}, Population: {config.GA_PARAMS['npop']}")
    print("\nUsage:")
    print("  python run_xor.py --all")
    print("  python run_xor.py --gates XOR")
    print("  python run_xor.py --gates XOR XNOR")
    print("  python run_xor.py --config-summary")
    print("=" * 70 + "\n")


def parse_gates(gate_args):
    selected = []
    for g in gate_args:
        name = g.upper()
        if name in config.AVAILABLE_GATES:
            selected.append(config.AVAILABLE_GATES.index(name))
    return selected


# ==============================================================================
#                           EVALUATION / PLOTS
# ==============================================================================
def evaluate_logic_gate(network, weights, gate_name, num_inputs):
    """Evaluate the trained 1-hidden-layer network on the four canonical inputs."""
    test_inputs = config.ANALYSIS_PARAMS['test_inputs']
    print(f"\nEvaluating {gate_name} Gate:")
    print("Input\t\t\tOutput\t\tLog10(Output)")
    print("-" * 55)

    wH = weights[0:num_inputs * network.nhidden1].reshape(network.nhidden1, num_inputs)
    wO = weights[num_inputs * network.nhidden1:]

    outputs = []
    for inp in test_inputs:
        out = network.forward(inp, wH, wO)
        log_out = np.log10(out) if out > 0 else float('-inf')
        outputs.append(out)
        print(f"{inp}\t{out:.2e}\t{log_out:.2f}")
    return outputs


def create_plots(gate_indices, results):
    """Training, prediction and truth-table figures (same layout as run.py)."""
    plt.figure(1, figsize=(12, 5))
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.figure(2, figsize=(12, 5))
    plt.figure(3, figsize=(12, 5))

    ncol = max(len(gate_indices), 1)
    for idx, gate_idx in enumerate(gate_indices):
        gate_name = config.AVAILABLE_GATES[gate_idx]
        logic_data = results[gate_idx]['data']
        pos = idx + 1

        x = np.log10(logic_data[:, 0])
        y = np.log10(logic_data[:, 1])
        z_train = np.log10(logic_data[:, 2])
        z_pred = np.log10(logic_data[:, 3])

        plt.figure(1)
        plt.subplot(1, ncol, pos)
        plt.scatter(x, y, c=z_train, cmap='viridis', s=15, edgecolors='none')
        plt.colorbar()
        plt.xlabel('X1 (log10)'); plt.ylabel('X2 (log10)')
        plt.title(f'{gate_name} - Training')

        plt.figure(2)
        plt.subplot(1, ncol, pos)
        plt.scatter(x, y, c=z_pred, cmap='viridis', s=20, edgecolors='none')
        plt.colorbar()
        plt.xlabel('X1 (log10)'); plt.ylabel('X2 (log10)')
        plt.title(f'{gate_name} - Predicted')

        bar_data = results[gate_idx]['bar_data']
        plt.figure(3)
        plt.subplot(1, ncol, pos)
        bars = plt.bar(['00', '10', '01', '11'], bar_data['values'], color=bar_data['colors'])
        for bar, value in zip(bars, bar_data['values']):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f"{value:.2f}", ha='center')
        plt.ylabel('Output (log10)')
        plt.title(f'{gate_name} - Truth Table')

    for fig in (1, 2, 3):
        plt.figure(fig); plt.tight_layout()


# ==============================================================================
#                           OPTIMIZATION
# ==============================================================================
def run_optimization(gate_indices):
    ndata = config.DATA_PARAMS['default_ndata']
    ntest = config.DATA_PARAMS['default_ntest']
    print(f"\nGenerating {ndata} training and {ntest} test data...")

    input_range = config.DATA_PARAMS['input_range']
    X_train = (10 ** np.random.uniform(*input_range, 2 * ndata)).reshape(ndata, 2)
    X_test = (10 ** np.random.uniform(*input_range, 2 * ntest)).reshape(ntest, 2)
    num_inputs = X_train.shape[1]

    on_cutoff = config.NN_PARAMS['on_cutoff']
    off_cutoff = config.NN_PARAMS['off_cutoff']

    results = {}
    all_top_solutions = {}

    for ii in gate_indices:
        gate_name = config.AVAILABLE_GATES[ii]
        print(f"\n{'=' * 70}\nProcessing {gate_name}\n{'=' * 70}")

        gate_func = get_gate_function(gate_name)
        Y_train = gate_func(X_train, on_cutoff, off_cutoff)

        (opt_weights, opt_hidden1_topology, opt_hidden2_topology, opt_output_topology,
         opt_act_func_params, opt_x_positions, opt_y_positions, top_solutions) = \
            run_genetic_algorithm(X_train, Y_train, ndata, config, num_inputs, verbose=True)

        network = MLP(num_inputs, opt_hidden1_topology, opt_output_topology,
                      config, opt_act_func_params)

        opt_weights = np.array(opt_weights)
        wH = opt_weights[0:num_inputs * network.nhidden1].reshape(network.nhidden1, num_inputs)
        wO = opt_weights[num_inputs * network.nhidden1:]

        Y_test = gate_func(X_test, on_cutoff, off_cutoff)
        Y_pred = np.array([network.forward(X_test[i, :], wH, wO) for i in range(ntest)])

        logic_data = np.concatenate(
            (X_test, Y_test.reshape(-1, 1), Y_pred.reshape(-1, 1)), axis=1)

        bar_outputs = evaluate_logic_gate(network, opt_weights, gate_name, num_inputs)
        bar_values = np.log10(bar_outputs)
        rng = np.max(bar_values) - np.min(bar_values)
        normalized = (bar_values - np.min(bar_values)) / rng if rng != 0 else np.zeros_like(bar_values)
        bar_colors = plt.cm.viridis(normalized)

        # report the ON/OFF separation (fold change), gate-aware.
        # bar order is [00, 10, 01, 11]. XOR is ON for the single-high states
        # (10, 01); XNOR is ON for the matching states (00, 11).
        if gate_name == 'XOR':
            on_states, off_states = [1, 2], [0, 3]
        else:  # XNOR
            on_states, off_states = [0, 3], [1, 2]
        on_level = min(bar_values[i] for i in on_states)    # weakest ON (worst case)
        off_level = max(bar_values[i] for i in off_states)  # strongest OFF (worst case)
        print(f"  ON log10 ~ {on_level:.2f}, OFF log10 ~ {off_level:.2f}, "
              f"worst-case fold-change ~ 10^{(on_level - off_level):.2f}")

        base = config.OUTPUT_PARAMS['base_filename']
        np.save(f'{base}_weights_{gate_name}.npy', opt_weights)
        np.save(f'{base}_positions_{gate_name}.npy', [opt_x_positions, opt_y_positions])
        np.save(f'{base}_data_{gate_name}.npy', logic_data)
        np.save(f'{base}_truth_table_{gate_name}.npy',
                {'inputs': np.array(config.ANALYSIS_PARAMS['test_inputs']),
                 'outputs': np.array(bar_outputs),
                 'log10_outputs': np.array(bar_values)}, allow_pickle=True)

        results[ii] = {'data': logic_data,
                       'topology': opt_hidden1_topology,
                       'weights': opt_weights,
                       'bar_data': {'values': bar_values, 'colors': bar_colors}}
        all_top_solutions[gate_name] = top_solutions

        plot_spatial_topology(
            opt_x_positions, opt_y_positions, num_inputs,
            opt_hidden1_topology, opt_output_topology, opt_weights, config,
            title=f'{gate_name} gate - spatial topology',
            path_no_ext=f'{base}_topology_{gate_name}')

        print(f"\nCompleted {gate_name}: hidden={opt_hidden1_topology}, "
              f"output={opt_output_topology}")

    return results, all_top_solutions


def save_top_solutions(all_top_solutions, selected_gates):
    base = config.OUTPUT_PARAMS['base_filename']
    gates_str = "_".join(selected_gates)
    with open(f"{base}_top_solutions_{gates_str}.txt", 'w') as f:
        f.write("=" * 70 + "\nTOP PERFORMING SOLUTIONS (XOR/XNOR)\n" + "=" * 70 + "\n\n")
        for gate_name in selected_gates:
            f.write(f"\n{'=' * 70}\nGATE: {gate_name}\n{'=' * 70}\n\n")
            for sol in all_top_solutions[gate_name]:
                f.write(f"Rank {sol['rank']}:\n")
                f.write(f"  Fitness: {sol['fitness']:.6f}\n")
                f.write(f"  Hidden layer Topology: {sol['hidden1_topology']}\n")
                f.write(f"  Output: {sol['output_topology']}\n")
                f.write(f"  X Positions: {sol['x_positions']}\n")
                f.write(f"  Y Positions: {sol['y_positions']}\n")
                f.write(f"  Weights (first 10): {sol['weights'][:10]}\n")
                f.write("\n" + "-" * 70 + "\n\n")
    np.save(f"{base}_top_solutions_{gates_str}.npy", all_top_solutions, allow_pickle=True)
    print(f"\nTop solutions saved: {base}_top_solutions_{gates_str}.txt/.npy")


# ==============================================================================
#                           MAIN
# ==============================================================================
def main():
    if len(sys.argv) == 1:
        print_usage()
        return

    parser = argparse.ArgumentParser(description='XOR/XNOR Optimizer (2 Inputs)')
    parser.add_argument('--gates', nargs='+', help='Gate names (XOR XNOR)')
    parser.add_argument('--all', action='store_true', help='Run XOR and XNOR')
    parser.add_argument('--config-summary', action='store_true', help='Show config')
    args = parser.parse_args()

    if args.config_summary:
        config.print_config_summary()
        print(f"Hidden layer size range: "
              f"{config.GA_PARAMS['min_hidden1_size']}-{config.GA_PARAMS['max_hidden1_size']}")
        return

    if args.all:
        selected = list(range(len(config.AVAILABLE_GATES)))
    elif args.gates:
        selected = parse_gates(args.gates)
    else:
        print("No gates selected.")
        return

    if not selected:
        print("No valid gates. Choose from: XOR, XNOR.")
        return

    selected_gates = [config.AVAILABLE_GATES[i] for i in selected]
    print(f"\nRunning gates: {selected_gates}")

    try:
        results, all_top_solutions = run_optimization(selected)
        create_plots(selected, results)

        base = config.OUTPUT_PARAMS['base_filename']
        gates_str = "_".join(selected_gates)
        save_pub(plt.figure(1), f"{base}_training_{gates_str}")
        save_pub(plt.figure(2), f"{base}_prediction_{gates_str}")
        save_pub(plt.figure(3), f"{base}_truth_table_{gates_str}")

        with open(f"{base}_best_topology_{gates_str}.txt", 'w') as f:
            f.write("BEST NETWORK TOPOLOGIES (XOR/XNOR)\n" + "=" * 70 + "\n\n")
            for idx in selected:
                gate_name = config.AVAILABLE_GATES[idx]
                sol = all_top_solutions.get(gate_name, [])[0]
                f.write(f"{gate_name}: Hidden={sol['hidden1_topology']}, "
                        f"Output={sol['output_topology']}\n")

        save_top_solutions(all_top_solutions, selected_gates)

        print(f"\n{'=' * 70}\nRESULTS SAVED\n{'=' * 70}")
        print(f"Plots:    {base}_training/prediction/truth_table_{gates_str}.png/.pdf")
        print(f"Arrays:   {base}_weights/positions/data/truth_table_<gate>.npy")
        print(f"Topology: {base}_best_topology_{gates_str}.txt")
        print(f"{'=' * 70}\n")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
