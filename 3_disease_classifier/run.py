# ==============================================================================
# DISEASE_CLASSIFIER_OPTIMIZER.PY - Module 3: KIRC Disease Classifier (3 Inputs)
# ==============================================================================
# Optimizes neural networks for kidney cancer (KIRC) classification
# Uses 3 miRNA features with 2 hidden layers and activation parameter optimization
# ==============================================================================

import os
import sys
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import argparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# Add parent directory to path to import common files
sys.path.append('..')
from GA import run_genetic_algorithm
from mlp import MLP
from loss import loss_fn
from plot_style import apply_pub_style, plot_spatial_topology, save_pub

# Import local modules
from config import Config

# Clear terminal
os.system('cls' if os.name == 'nt' else 'clear')

# Publication-ready figure style for every plot
apply_pub_style()

# Load configuration
config = Config()

# ==============================================================================
#                       COMMAND LINE INTERFACE
# ==============================================================================

def print_usage():
    """Print usage information"""
    print("\n" + "="*70)
    print("KIRC DISEASE CLASSIFIER OPTIMIZER (3 INPUTS)")
    print("="*70)
    print(f"Data file: {config.DATA_PARAMS['csv_file']}")
    print(f"Features: {', '.join(config.DATA_PARAMS['features'])}")
    print(f"Train-Test Split: 85% training / 15% testing")
    print(f"Generations: {config.GA_PARAMS['ngen']}")
    print(f"Population: {config.GA_PARAMS['npop']}")
    print(f"Top solutions to save: {config.OUTPUT_PARAMS['save_top_n']}")
    print("\nUsage:")
    print("  python run.py --run")
    print("  python run.py --config-summary")
    print("="*70 + "\n")


# ==============================================================================
#                       DATA LOADING AND PREPROCESSING
# ==============================================================================

def load_and_preprocess_data():
    """
    Load and preprocess KIRC data with train-test split (85%-15%)
    """
    print("\n" + "="*70)
    print("LOADING AND PREPROCESSING KIRC DATA")
    print("="*70)

    # Load CSV
    csv_file = config.DATA_PARAMS['csv_file']
    csv_data = pd.read_csv(csv_file)
    print(f"Data loaded: {csv_data.shape}")

    # Extract miRNA columns
    features = config.DATA_PARAMS['features']
    print(f"Features: {features}")

    miR_200c_raw = csv_data[features[0]].values
    miR_204_raw = csv_data[features[1]].values
    miR_887_raw = csv_data[features[2]].values

    # Log transform and normalize (following original preprocessing)
    c = 1
    miR_200c_log = np.log10(miR_200c_raw - np.min(miR_200c_raw) + c)
    miR_204_log = np.log10(miR_204_raw - np.min(miR_204_raw) + c)
    miR_887_log = np.log10(miR_887_raw - np.min(miR_887_raw) + c)

    miR_200c = (miR_200c_log - np.min(miR_200c_log)) / (np.max(miR_200c_log) - np.min(miR_200c_log))
    miR_204 = (miR_204_log - np.min(miR_204_log)) / (np.max(miR_204_log) - np.min(miR_204_log))
    miR_887 = (miR_887_log - np.min(miR_887_log)) / (np.max(miR_887_log) - np.min(miR_887_log))

    # Stack features
    X_normalized = np.stack([miR_200c, miR_204, miR_887], axis=1)

    # Rescale from (0, 1) to (rescale_min, rescale_max) from config
    rescale_min = config.NN_PARAMS['rescale_min']
    rescale_max = config.NN_PARAMS['rescale_max']
    X = X_normalized * (rescale_max - rescale_min) + rescale_min

    # Generate labels: Y=0 if Healthy, else Y=1
    Y = (csv_data[config.DATA_PARAMS['target']].str.lower() != 'healthy').astype(int).values

    # Split data into train (85%) and test (15%)
    test_size = 1 - 0.85  # 15% for testing
    random_state = config.DATA_PARAMS.get('random_state', 42)

    X_train, X_test, X_norm_train, X_norm_test, Y_train, Y_test = train_test_split(
        X, X_normalized, Y,
        test_size=test_size,
        random_state=random_state,
        stratify=Y  # Maintain class distribution
    )

    ndata_train = X_train.shape[0]
    ndata_test = X_test.shape[0]

    print(f"Total samples: {len(Y)}")
    print(f"Training samples: {ndata_train} ({ndata_train/len(Y)*100:.1f}%)")
    print(f"Testing samples: {ndata_test} ({ndata_test/len(Y)*100:.1f}%)")
    print(f"\nTraining set - Class 0 (Healthy): {np.sum(Y_train == 0)}, Class 1 (KIRC): {np.sum(Y_train == 1)}")
    print(f"Testing set - Class 0 (Healthy): {np.sum(Y_test == 0)}, Class 1 (KIRC): {np.sum(Y_test == 1)}")
    print("="*70 + "\n")

    return X_train, X_test, X_norm_train, X_norm_test, Y_train, Y_test, features


# ==============================================================================
#                       VISUALIZATION FUNCTIONS
# ==============================================================================

def create_plots(X_train, Y_train_true, Y_train_pred, X_test, Y_test_true, Y_test_pred, features):
    """Create 3D visualization plots for train and test data"""
    plt.figure(1, figsize=(15, 10))
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False

    # Training data - True labels
    plt.subplot(2, 2, 1, projection='3d')
    ax1 = plt.gca()
    ax1.set_facecolor('none')
    scatter1 = ax1.scatter(X_train[:, 0], X_train[:, 1], X_train[:, 2],
                          c=Y_train_true, cmap='bwr', s=25, alpha=0.6,
                          edgecolors='w', linewidth=0.5)
    ax1.set_xlabel(features[0], color='black')
    ax1.set_ylabel(features[1], color='black')
    ax1.set_zlabel(features[2], color='black')
    ax1.tick_params(colors='black')
    cbar1 = plt.colorbar(scatter1, ax=ax1)
    cbar1.set_ticks([0, 1])
    cbar1.set_ticklabels(['Healthy', 'KIRC'])
    ax1.zaxis.set_rotate_label(False)
    ax1.view_init(azim=-120)
    ax1.xaxis.pane.fill = False
    ax1.yaxis.pane.fill = False
    ax1.zaxis.pane.fill = False
    ax1.set_title('Training Data (True Labels)')

    # Training data - Predicted labels
    plt.subplot(2, 2, 2, projection='3d')
    ax2 = plt.gca()
    ax2.set_facecolor('none')
    scatter2 = ax2.scatter(X_train[:, 0], X_train[:, 1], X_train[:, 2],
                          c=Y_train_pred, cmap='bwr', s=25, alpha=0.6,
                          edgecolors='w', linewidth=0.5)
    ax2.set_xlabel(features[0], color='black')
    ax2.set_ylabel(features[1], color='black')
    ax2.set_zlabel(features[2], color='black')
    ax2.tick_params(colors='black')
    cbar2 = plt.colorbar(scatter2, ax=ax2)
    cbar2.set_ticks([0, 1])
    cbar2.set_ticklabels(['Healthy', 'KIRC'])
    ax2.zaxis.set_rotate_label(False)
    ax2.view_init(azim=-120)
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False
    ax2.set_title('Training Data (Predicted)')

    # Test data - True labels
    plt.subplot(2, 2, 3, projection='3d')
    ax3 = plt.gca()
    ax3.set_facecolor('none')
    scatter3 = ax3.scatter(X_test[:, 0], X_test[:, 1], X_test[:, 2],
                          c=Y_test_true, cmap='bwr', s=25, alpha=0.6,
                          edgecolors='w', linewidth=0.5)
    ax3.set_xlabel(features[0], color='black')
    ax3.set_ylabel(features[1], color='black')
    ax3.set_zlabel(features[2], color='black')
    ax3.tick_params(colors='black')
    cbar3 = plt.colorbar(scatter3, ax=ax3)
    cbar3.set_ticks([0, 1])
    cbar3.set_ticklabels(['Healthy', 'KIRC'])
    ax3.zaxis.set_rotate_label(False)
    ax3.view_init(azim=-120)
    ax3.xaxis.pane.fill = False
    ax3.yaxis.pane.fill = False
    ax3.zaxis.pane.fill = False
    ax3.set_title('Test Data (True Labels)')

    # Test data - Predicted labels
    plt.subplot(2, 2, 4, projection='3d')
    ax4 = plt.gca()
    ax4.set_facecolor('none')
    scatter4 = ax4.scatter(X_test[:, 0], X_test[:, 1], X_test[:, 2],
                          c=Y_test_pred, cmap='bwr', s=25, alpha=0.6,
                          edgecolors='w', linewidth=0.5)
    ax4.set_xlabel(features[0], color='black')
    ax4.set_ylabel(features[1], color='black')
    ax4.set_zlabel(features[2], color='black')
    ax4.tick_params(colors='black')
    cbar4 = plt.colorbar(scatter4, ax=ax4)
    cbar4.set_ticks([0, 1])
    cbar4.set_ticklabels(['Healthy', 'KIRC'])
    ax4.zaxis.set_rotate_label(False)
    ax4.view_init(azim=-120)
    ax4.xaxis.pane.fill = False
    ax4.yaxis.pane.fill = False
    ax4.zaxis.pane.fill = False
    ax4.set_title('Test Data (Predicted)')

    plt.tight_layout()


def plot_confusion_matrices(Y_train_true, Y_train_pred, Y_test_true, Y_test_pred):
    """Plot confusion matrices for train and test sets"""
    from matplotlib import pyplot as plt
    import numpy as np

    # Calculate confusion matrices
    cm_train = confusion_matrix(Y_train_true, Y_train_pred)
    cm_test = confusion_matrix(Y_test_true, Y_test_pred)

    plt.figure(3, figsize=(12, 5))

    # Training confusion matrix
    plt.subplot(1, 2, 1)
    plt.imshow(cm_train, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Training Set Confusion Matrix', fontsize=14)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Healthy', 'KIRC'], rotation=45)
    plt.yticks(tick_marks, ['Healthy', 'KIRC'])

    # Add text annotations
    thresh = cm_train.max() / 2.
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm_train[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm_train[i, j] > thresh else "black",
                    fontsize=20)

    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()

    # Test confusion matrix
    plt.subplot(1, 2, 2)
    plt.imshow(cm_test, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Test Set Confusion Matrix', fontsize=14)
    plt.colorbar()
    plt.xticks(tick_marks, ['Healthy', 'KIRC'], rotation=45)
    plt.yticks(tick_marks, ['Healthy', 'KIRC'])

    # Add text annotations
    thresh = cm_test.max() / 2.
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm_test[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm_test[i, j] > thresh else "black",
                    fontsize=20)

    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()


def plot_activation_functions(act_func_params):
    """Plot optimized activation functions"""
    def response_hp(x, params):
        KH, nH = params[0], params[1]
        return (x**nH) / (KH**nH + x**nH)

    def response_lp(x, params):
        KL, nL = params[2], params[3]
        return (KL**nL) / (KL**nL + x**nL)

    plt.figure(2, figsize=(7, 5))
    # Use defined x range for plotting
    rescale_min = config.NN_PARAMS['rescale_min']
    rescale_max = config.NN_PARAMS['rescale_max']
    x_plot = np.linspace(rescale_min, rescale_max, 50000)
    y_hp = response_hp(x_plot, act_func_params)
    y_lp = response_lp(x_plot, act_func_params)

    plt.plot(x_plot, y_hp, label='High Pass', color='#0072B2', linewidth=3)
    plt.plot(x_plot, y_lp, label='Low Pass', color='#D55E00', linewidth=3, linestyle='--')
    plt.tick_params(axis='both', which='major', labelsize=16)
    plt.xlim([config.NN_PARAMS['rescale_min'], config.NN_PARAMS['rescale_max']])  # operating window
    plt.xscale('log')
    plt.ylim([0, 1.05])
    plt.xlabel('Input', fontsize=18)
    plt.ylabel('Output', fontsize=18)
    plt.grid(True, linestyle=':', linewidth=1, alpha=0.7)
    plt.legend(fontsize=18, frameon=False, loc='upper right')
    plt.grid(False)   # publication style: no grey grid lines
    plt.tight_layout()


# ==============================================================================
#                       OPTIMIZATION AND TESTING
# ==============================================================================

def run_optimization():
    """Run optimization for KIRC classifier with train-test split"""

    # Load and preprocess data with train-test split
    X_train, X_test, X_norm_train, X_norm_test, Y_train, Y_test, features = load_and_preprocess_data()

    # Get num_inputs from data shape
    num_inputs = X_train.shape[1]  # Should be 3
    ndata_train = X_train.shape[0]
    ndata_test = X_test.shape[0]

    print("Starting optimization...")
    print(f"Network: {num_inputs} inputs → 2 hidden layers → 1 output")
    print(f"Optimizing activation parameters: Yes")
    print(f"Training on {ndata_train} samples\n")

    # Run genetic algorithm on TRAINING data only
    (opt_weights, opt_hidden1_topology, opt_hidden2_topology, opt_output_topology,
     opt_act_func_params, opt_x_positions, opt_y_positions, top_solutions) = run_genetic_algorithm(
        X_train, Y_train, ndata_train, config, num_inputs, verbose=True
    )

    # Create network
    network = MLP(num_inputs, [opt_hidden1_topology, opt_hidden2_topology],
                  opt_output_topology, config, opt_act_func_params)

    # Unpack weights
    nHN1 = len(opt_hidden1_topology)
    nHN2 = len(opt_hidden2_topology)
    opt_weights = np.array(opt_weights)
    wH1 = opt_weights[0:num_inputs*nHN1].reshape(nHN1, num_inputs)
    wH2 = opt_weights[num_inputs*nHN1:num_inputs*nHN1+nHN1*nHN2].reshape(nHN2, nHN1)
    wO = opt_weights[num_inputs*nHN1+nHN1*nHN2:]

    # Generate predictions for TRAINING set
    Y_train_pred = np.zeros(ndata_train)
    for i in range(ndata_train):
        Y_train_pred[i] = network.forward(X_train[i, :], wH1, wH2, wO)

    # Binarize predictions (>0.5 → 1, else 0)
    Y_train_pred_binary = (Y_train_pred > 0.5).astype(int)

    # Calculate training accuracy
    train_accuracy = np.mean(Y_train_pred_binary == Y_train)

    # Generate predictions for TEST set
    Y_test_pred = np.zeros(ndata_test)
    for i in range(ndata_test):
        Y_test_pred[i] = network.forward(X_test[i, :], wH1, wH2, wO)

    # Binarize predictions
    Y_test_pred_binary = (Y_test_pred > 0.5).astype(int)

    # Calculate test accuracy
    test_accuracy = np.mean(Y_test_pred_binary == Y_test)

    # Prepare data for saving
    train_data = np.concatenate((X_train, Y_train.reshape(-1, 1), Y_train_pred_binary.reshape(-1, 1)), axis=1)
    test_data = np.concatenate((X_test, Y_test.reshape(-1, 1), Y_test_pred_binary.reshape(-1, 1)), axis=1)

    # Create visualization plots
    create_plots(X_norm_train, Y_train, Y_train_pred_binary,
                X_norm_test, Y_test, Y_test_pred_binary, features)

    # Plot confusion matrices
    plot_confusion_matrices(Y_train, Y_train_pred_binary, Y_test, Y_test_pred_binary)

    # Plot activation functions
    plot_activation_functions(opt_act_func_params)

    # Save plots
    base_name = config.OUTPUT_PARAMS['base_filename']

    save_pub(plt.figure(1), f"{base_name}_training_test_comparison")
    save_pub(plt.figure(2), f"{base_name}_activation_functions")
    save_pub(plt.figure(3), f"{base_name}_confusion_matrices")

    # Spatial topology (colony layout / wiring diagram), publication style
    plot_spatial_topology(
        opt_x_positions, opt_y_positions, num_inputs,
        [list(opt_hidden1_topology), list(opt_hidden2_topology)],
        opt_output_topology, opt_weights, config,
        title='KIRC classifier - spatial topology',
        path_no_ext=f'{base_name}_topology',
        input_labels=features)

    # Save data files
    np.save(f'{base_name}_train_input_data.npy', X_train)
    np.save(f'{base_name}_train_output_data.npy', train_data)
    np.save(f'{base_name}_test_input_data.npy', X_test)
    np.save(f'{base_name}_test_output_data.npy', test_data)
    np.save(f'{base_name}_weights.npy', opt_weights)
    np.save(f'{base_name}_hidden1_topology.npy', opt_hidden1_topology)
    np.save(f'{base_name}_hidden2_topology.npy', opt_hidden2_topology)
    np.save(f'{base_name}_output_topology.npy', opt_output_topology)
    np.save(f'{base_name}_act_func_params.npy', opt_act_func_params)
    np.save(f'{base_name}_x_positions.npy', opt_x_positions)
    np.save(f'{base_name}_y_positions.npy', opt_y_positions)

    # Save top solutions
    save_top_solutions(top_solutions, base_name)

    # Print classification reports
    print(f"\n{'='*70}")
    print("CLASSIFICATION REPORT - TRAINING SET")
    print(f"{'='*70}")
    print(classification_report(Y_train, Y_train_pred_binary, target_names=['Healthy', 'KIRC']))

    print(f"\n{'='*70}")
    print("CLASSIFICATION REPORT - TEST SET")
    print(f"{'='*70}")
    print(classification_report(Y_test, Y_test_pred_binary, target_names=['Healthy', 'KIRC']))

    print(f"\n{'='*70}")
    print("OPTIMIZATION COMPLETE!")
    print(f"{'='*70}")
    print(f"Best Hidden Layer 1: {opt_hidden1_topology}")
    print(f"Best Hidden Layer 2: {opt_hidden2_topology}")
    print(f"Best Output: {opt_output_topology}")
    print(f"Optimized activation params: {opt_act_func_params}")
    print(f"\nTRAINING SET RESULTS:")
    print(f"  Accuracy: {train_accuracy*100:.2f}%")
    print(f"  Predicted KIRC cases: {np.sum(Y_train_pred_binary == 1)}")
    print(f"  Actual KIRC cases: {np.sum(Y_train == 1)}")
    print(f"\nTEST SET RESULTS:")
    print(f"  Accuracy: {test_accuracy*100:.2f}%")
    print(f"  Predicted KIRC cases: {np.sum(Y_test_pred_binary == 1)}")
    print(f"  Actual KIRC cases: {np.sum(Y_test == 1)}")
    print(f"{'='*70}\n")

    print(f"{'='*70}")
    print("RESULTS SAVED")
    print(f"{'='*70}")
    print(f"Plots:")
    print(f"  - {base_name}_training_test_comparison.png (4-panel 3D plots)")
    print(f"  - {base_name}_confusion_matrices.png")
    print(f"  - {base_name}_activation_functions.png")
    print(f"Data files:")
    print(f"  - {base_name}_train_*.npy (training data)")
    print(f"  - {base_name}_test_*.npy (test data)")
    print(f"  - {base_name}_weights.npy, *_topology.npy, etc.")
    print(f"Top solutions:")
    print(f"  - {base_name}_top_solutions.txt/npy")
    print(f"{'='*70}\n")


def save_top_solutions(top_solutions, base_name):
    """Save top N performing solutions to file"""
    filename = f"{base_name}_top_solutions.txt"

    with open(filename, 'w') as f:
        f.write("="*70 + "\n")
        f.write("TOP PERFORMING SOLUTIONS - KIRC CLASSIFIER\n")
        f.write("="*70 + "\n\n")

        for sol in top_solutions:
            f.write(f"Rank {sol['rank']}:\n")
            f.write(f"  Fitness: {sol['fitness']:.6f}\n")
            f.write(f"  Hidden1 Topology: {sol['hidden1_topology']}\n")
            f.write(f"  Hidden2 Topology: {sol['hidden2_topology']}\n")
            f.write(f"  Output: {sol['output_topology']}\n")
            f.write(f"  Act Func Params: {sol['act_func_params']}\n")
            f.write(f"  X Positions: {sol['x_positions']}\n")
            f.write(f"  Y Positions: {sol['y_positions']}\n")
            f.write(f"  Weights (first 10): {sol['weights'][:10]}\n")
            f.write("\n" + "-"*70 + "\n\n")

    print(f"Top solutions saved to: {filename}")

    # Also save as numpy file
    np_filename = f"{base_name}_top_solutions.npy"
    np.save(np_filename, top_solutions, allow_pickle=True)
    print(f"Top solutions (numpy format) saved to: {np_filename}")


# ==============================================================================
#                       MAIN EXECUTION
# ==============================================================================

def main():
    """Main execution function"""

    if len(sys.argv) == 1:
        print_usage()
        return

    parser = argparse.ArgumentParser(description='KIRC Disease Classifier Optimizer (3 Inputs)')
    parser.add_argument('--run', action='store_true', help='Run optimization')
    parser.add_argument('--config-summary', action='store_true', help='Show config')

    args = parser.parse_args()

    if args.config_summary:
        config.print_config_summary()
        return

    if args.run:
        try:
            run_optimization()
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
        except Exception as e:
            print(f"Error: {e}")
            raise
    else:
        print("No action specified.")
        print_usage()


if __name__ == "__main__":
    main()