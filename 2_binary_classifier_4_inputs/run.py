# ==============================================================================
# RUN.PY - Module 2: Binary Classifier (4 Inputs, 0-9 range)
# ==============================================================================

import os
import sys
import numpy as np
from matplotlib import pyplot as plt
import matplotlib.patches as mpatches
import argparse

sys.path.append('..')
from GA import run_genetic_algorithm
from mlp import MLP
from plot_style import apply_pub_style, plot_spatial_topology, save_pub
from config import Config
import data_generator as datagen

os.system('cls' if os.name == 'nt' else 'clear')
apply_pub_style()
config = Config()

def print_usage():
    print("\n" + "="*70)
    print("BINARY CLASSIFIER (4 INPUTS, 0-9)")
    print("="*70)
    print(f"Operations: {', '.join(config.AVAILABLE_OPERATIONS)}")
    print(f"Generations: {config.GA_PARAMS['ngen']}")
    print(f"Population: {config.GA_PARAMS['npop']}")
    print(f"Top solutions to save: {config.OUTPUT_PARAMS['save_top_n']}")
    print("\nUsage:")
    print("  python run.py --operations Prime Vowel")
    print("  python run.py --all")
    print("  python run.py --config-summary")
    print("="*70 + "\n")

def parse_operations(op_args):
    selected = []
    for op in op_args:
        op_name = op.capitalize()
        if op_name == 'Perfectpower':
            op_name = 'PerfectPower'
        if op_name in config.AVAILABLE_OPERATIONS:
            selected.append(config.AVAILABLE_OPERATIONS.index(op_name))
    return selected

def create_plots(operation_indices, results):
    def get_color(y, off, on):
        norm = np.clip((y - off) / (on - off), 0, 1)
        return plt.cm.RdYlGn(norm)

    for idx, op_idx in enumerate(operation_indices):
        op_name = config.AVAILABLE_OPERATIONS[op_idx]
        data = results[op_idx]['data']
        x, y_test, y_pred = data[:, 0], data[:, 1], data[:, 2]
        y_test_log = np.log10(y_test)
        y_pred_log = np.log10(y_pred)
        on = config.NN_PARAMS['on_cutoff']
        off = config.NN_PARAMS['off_cutoff']
        colors_test = [get_color(y, np.log10(off), np.log10(on)) for y in y_test_log]
        colors_pred = [get_color(y, np.log10(off), np.log10(on)) for y in y_pred_log]

        plt.figure(idx, figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.bar(x, y_test_log, color=colors_test)
        plt.xlabel('Input', fontsize=14)
        plt.ylabel('Output (log10)', fontsize=14)
        plt.title('Desired', fontsize=16)
        plt.xticks(x, [chr(65+int(i)) for i in x] if op_name == 'Vowel' else [int(i) for i in x])
        plt.legend(handles=[mpatches.Patch(color='green', label='Yes'),
                           mpatches.Patch(color='red', label='No')], loc='upper right')

        plt.subplot(1, 2, 2)
        plt.bar(x, y_pred_log, color=colors_pred)
        plt.xlabel('Input', fontsize=14)
        plt.ylabel('Output (log10)', fontsize=14)
        plt.title('Predicted', fontsize=16)
        plt.xticks(x, [chr(65+int(i)) for i in x] if op_name == 'Vowel' else [int(i) for i in x])
        plt.tight_layout()

def save_top_solutions(top_solutions, base_name, op_name):
    """Save top N performing solutions to file"""
    filename = f"{base_name}_top_solutions_{op_name}.txt"

    with open(filename, 'w') as f:
        f.write("="*70 + "\n")
        f.write(f"TOP PERFORMING SOLUTIONS - {op_name}\n")
        f.write("="*70 + "\n\n")

        for sol in top_solutions:
            f.write(f"Rank {sol['rank']}:\n")
            f.write(f"  Fitness: {sol['fitness']:.6f}\n")
            f.write(f"  Topology: {sol['hidden1_topology']}\n")
            f.write(f"  Output: {sol['output_topology']}\n")
            f.write(f"  X Positions: {sol['x_positions']}\n")
            f.write(f"  Y Positions: {sol['y_positions']}\n")
            f.write(f"  Weights (first 10): {sol['weights'][:10]}\n")
            f.write("\n" + "-"*70 + "\n\n")

    print(f"Top solutions saved to: {filename}")

    np_filename = f"{base_name}_top_solutions_{op_name}.npy"
    np.save(np_filename, top_solutions, allow_pickle=True)

def run_optimization(operation_indices):
    ndata = config.DATA_PARAMS['ndata']
    on_cutoff = config.NN_PARAMS['on_cutoff']
    off_cutoff = config.NN_PARAMS['off_cutoff']

    # Load data section (like Module 3)
    print("\n" + "="*70)
    print("GENERATING BINARY INPUT DATA")
    print("="*70)

    # inputs are encoded with input_on/input_off (operating window),
    # NOT with the reporter-level on_cutoff/off_cutoff. See data_generator.py.
    input_on = config.NN_PARAMS['input_on']
    input_off = config.NN_PARAMS['input_off']
    X_train, X2_train = datagen.create_binary_input_matrix(ndata, input_on, input_off)
    X_test, X2_test = datagen.create_binary_input_matrix(ndata, input_on, input_off)
    num_inputs = 4

    print(f"Total samples: {ndata}")
    print(f"Input range: 0-9 (4-bit binary)")
    print(f"Inputs: {num_inputs}")
    print("="*70 + "\n")

    results = {}

    for ii in operation_indices:
        op_name = config.AVAILABLE_OPERATIONS[ii]

        print("\n" + "="*70)
        print(f"PROCESSING: {op_name}")
        print("="*70)

        op_func = datagen.get_operation_function(op_name)
        Y_train = op_func(X2_train, on_cutoff, off_cutoff)

        # Count classes
        n_on = np.sum(Y_train == on_cutoff)
        n_off = np.sum(Y_train == off_cutoff)
        print(f"Class ON (True): {n_on}")
        print(f"Class OFF (False): {n_off}")

        print(f"\nStarting optimization...")
        print(f"Network: {num_inputs} inputs → 1 hidden layer → 1 output")
        print(f"Optimizing activation parameters: No\n")

        (opt_weights, opt_h1, opt_h2, opt_out, opt_act, opt_x, opt_y, top_sols) = run_genetic_algorithm(
            X_train, Y_train, ndata, config, num_inputs, verbose=True)

        network = MLP(num_inputs, opt_h1, opt_out, config, opt_act)
        opt_weights = np.array(opt_weights)
        wH = opt_weights[0:num_inputs*network.nhidden1].reshape(network.nhidden1, num_inputs)
        wO = opt_weights[num_inputs*network.nhidden1:]

        Y_test = op_func(X2_test, on_cutoff, off_cutoff)
        Y_pred = np.array([network.forward(X_test[i, :], wH, wO) for i in range(ndata)])

        data = np.concatenate((X2_test.reshape(-1,1), Y_test.reshape(-1,1), Y_pred.reshape(-1,1)), axis=1)

        # Optimization complete section (like Module 3)
        print(f"\n{'='*70}")
        print("OPTIMIZATION COMPLETE!")
        print(f"{'='*70}")
        print(f"Best Hidden Layer 1: {opt_h1}")
        print(f"Best Output: {opt_out}")
        print(f"X Positions: {opt_x}")
        print(f"Y Positions: {opt_y}")

        print(f"\n{op_name} Results:")
        print(f"{'Num':<8}{'Expected':<16}{'Predicted':<16}")
        print("-"*40)
        for i in range(ndata):
            print(f"{int(X2_test[i]):<8}{Y_test[i]:<16.2e}{Y_pred[i]:<16.2e}")
        print(f"{'='*70}\n")

        # Save files (matching Module 3 naming convention)
        base = config.OUTPUT_PARAMS['base_filename']
        np.save(f'{base}_weights_{op_name}.npy', opt_weights)
        np.save(f'{base}_x_positions_{op_name}.npy', opt_x)
        np.save(f'{base}_y_positions_{op_name}.npy', opt_y)
        np.save(f'{base}_output_data_{op_name}.npy', data)
        np.save(f'{base}_hidden1_topology_{op_name}.npy', opt_h1)
        np.save(f'{base}_output_topology_{op_name}.npy', opt_out)

        # Save top solutions
        save_top_solutions(top_sols, base, op_name)

        # Spatial topology (colony layout / wiring diagram), publication style
        plot_spatial_topology(
            opt_x, opt_y, num_inputs, opt_h1, opt_out, opt_weights, config,
            title=f'{op_name} - spatial topology',
            path_no_ext=f'{base}_topology_{op_name}',
            input_labels=['b3', 'b2', 'b1', 'b0'])

        results[ii] = {'data': data, 'topology': opt_h1, 'weights': opt_weights}

        # Results saved section (like Module 3)
        print(f"{'='*70}")
        print("RESULTS SAVED")
        print(f"{'='*70}")
        print(f"Plot: {base}_training_prediction_{op_name}.png")
        print(f"Top {config.OUTPUT_PARAMS['save_top_n']} solutions: {base}_top_solutions_{op_name}.txt/npy")
        print(f"Data files: {base}_*_{op_name}.npy")
        print(f"{'='*70}\n")

    return results

def main():
    if len(sys.argv) == 1:
        print_usage()
        return

    parser = argparse.ArgumentParser()
    parser.add_argument('--operations', nargs='+')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--config-summary', action='store_true')
    args = parser.parse_args()

    if args.config_summary:
        config.print_config_summary()
        return

    if args.all:
        selected = list(range(len(config.AVAILABLE_OPERATIONS)))
    elif args.operations:
        selected = parse_operations(args.operations)
    else:
        print("No operations selected.")
        return

    results = run_optimization(selected)
    create_plots(selected, results)

    base = config.OUTPUT_PARAMS['base_filename']
    for idx, op_idx in enumerate(selected):
        op_name = config.AVAILABLE_OPERATIONS[op_idx]
        save_pub(plt.figure(idx), f"{base}_training_prediction_{op_name}")

    print(f"\n{'='*70}")
    print("ALL OPERATIONS COMPLETE!")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
