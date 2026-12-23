# ==============================================================================
# GA.PY - Genetic Algorithm (Common for all modules)
# ==============================================================================
# Based on Module 3's implementation (most sophisticated)
# Flexible to handle:
# - 1 or 2 hidden layers
# - Variable number of inputs (2, 3, or 4)
# - Optimizable or fixed activation parameters
# ==============================================================================

import numpy as np
from mlp import MLP
from weights import calculate_weights_from_positions, calculate_distance
from loss import loss_fn


def _anneal_scale(gen_idx, ngen, scale_start, scale_end):
    """
    Linearly annealed position-mutation step size.

    The step is annealed from `scale_start` (broad geometric search early) down
    to `scale_end` (fine local refinement late). A step comparable to the colony
    separation lets the search keep improving the decision boundary instead of
    stalling once the easy majority region is fit.

    gen_idx runs over the evolution loop (1 .. ngen-1): returns scale_start at
    the first evolved generation and scale_end at the last.
    """
    denom = max(ngen - 2, 1)
    frac = min(max((gen_idx - 1) / denom, 0.0), 1.0)
    return scale_start + (scale_end - scale_start) * frac


def run_genetic_algorithm(X, Y, ndata, config, num_inputs, verbose=True, seed=None):
    """
    Run genetic algorithm to optimize neural network.

    The GA is stochastic. When `seed` is not None the NumPy global RNG is
    seeded, so a run is exactly repeatable and the repeated-runs and
    cross-validation analysis scripts can control variability.

    Parameters:
    -----------
    X : array (ndata, num_inputs)
        Input training data
    Y : array (ndata,)
        Target outputs
    ndata : int
        Number of training samples
    config : Config
        Configuration object with all parameters
    num_inputs : int
        Number of inputs (extracted from X.shape[1])
    verbose : bool
        Print progress information

    Returns:
    --------
    opt_weights : array
        Optimized connection weights
    opt_hidden1_topology : list
        Best hidden layer 1 topology
    opt_hidden2_topology : list or None
        Best hidden layer 2 topology (None if 1-layer network)
    opt_output_topology : str
        Best output node type
    opt_act_func_params : list or None
        Optimized activation parameters (None if not optimizing)
    opt_x_positions : list
        Optimized X coordinates
    opt_y_positions : list
        Optimized Y coordinates
    top_solutions : list
        Top N best solutions
    """

    # Reproducibility: seed the global RNG if requested
    if seed is not None:
        np.random.seed(seed)

    # Get parameters from config
    num_hidden_layers = config.NETWORK['num_hidden_layers']
    optimize_act_params = config.NETWORK['optimize_act_params']

    ngen = config.GA_PARAMS['ngen']
    npop = config.GA_PARAMS['npop']
    mutation_prob = config.GA_PARAMS['mutation_prob']
    pop_cut_ratio = config.GA_PARAMS['pop_cut_ratio']

    min_h1_size = config.GA_PARAMS['min_hidden1_size']
    max_h1_size = config.GA_PARAMS['max_hidden1_size']

    if num_hidden_layers == 2:
        min_h2_size = config.GA_PARAMS['min_hidden2_size']
        max_h2_size = config.GA_PARAMS['max_hidden2_size']

    recombination_ratio = config.GA_PARAMS['recombination_ratio']

    # Position-mutation step size (annealed start -> end over the generations).
    # Read from config with defaults so existing config files still work.
    # Start ~12 units (~1.2 mm) gives broad geometric exploration, end ~3 units
    # (~0.3 mm) gives fine local refinement. Set both equal to recover a fixed
    # step, or both to 2 to reproduce the original behaviour.
    pos_mut_scale_start = config.GA_PARAMS.get('pos_mut_scale_start', 12.0)
    pos_mut_scale_end = config.GA_PARAMS.get('pos_mut_scale_end', 3.0)

    # Spatial parameters
    min_distance = config.SPATIAL_PARAMS['min_distance']
    input_x_range = config.SPATIAL_PARAMS['input_nodes_x_range']
    input_y_range = config.SPATIAL_PARAMS['input_nodes_y_range']
    hidden_x_range = config.SPATIAL_PARAMS['hidden_nodes_x_range']
    hidden_y_range = config.SPATIAL_PARAMS['hidden_nodes_y_range']
    output_x_fixed = config.SPATIAL_PARAMS['output_node_x_range'][0]
    output_y_fixed = config.SPATIAL_PARAMS['output_node_y_range'][0]
    new_x_range = config.SPATIAL_PARAMS['new_node_x_range']
    new_y_range = config.SPATIAL_PARAMS['new_node_y_range']
    #input_hidden_range = (min(input_x_range[0], hidden_x_range[0]),
    #                      max(input_x_range[1], hidden_x_range[1]))

    # Calculate population segments
    pop_cut = int(npop * pop_cut_ratio)
    nrecomb = int(npop * recombination_ratio)

    if verbose:
        print("="*70)
        print("GENETIC ALGORITHM - OPTIMIZATION")
        print("="*70)
        print(f"Network: {num_inputs} inputs → ", end="")
        if num_hidden_layers == 1:
            print(f"hidden1 ({min_h1_size}-{max_h1_size}) → output")
        else:
            print(f"hidden1 ({min_h1_size}-{max_h1_size}) → hidden2 ({min_h2_size}-{max_h2_size}) → output")
        print(f"Optimize activation params: {optimize_act_params}")
        print(f"Generations: {ngen}")
        print(f"Population: {npop}")
        print(f"Training samples: {ndata}")
        print("="*70)

    # Initialize storage
    fitness = np.zeros([ngen, npop])
    hidden1_topology = [[None for _ in range(npop)] for _ in range(ngen)]
    hidden2_topology = [[None for _ in range(npop)] for _ in range(ngen)] if num_hidden_layers == 2 else None
    output_topology = [[None for _ in range(npop)] for _ in range(ngen)]
    weights = [[None for _ in range(npop)] for _ in range(ngen)]
    x_positions = [[None for _ in range(npop)] for _ in range(ngen)]
    y_positions = [[None for _ in range(npop)] for _ in range(ngen)]

    if optimize_act_params:
        act_func_params = [[None for _ in range(npop)] for _ in range(ngen)]
    else:
        act_func_params = None

    act_func = config.NN_PARAMS['activation_functions']

    # ==========================================================================
    #                    INITIALIZE GENERATION 0
    # ==========================================================================
    if verbose:
        print("\nInitializing generation 0...")

    for pop in range(npop):
        # Initialize hidden layer 1 topology (AS LIST!)
        h1_size = np.random.randint(min_h1_size, max_h1_size + 1)
        hidden1_topology[0][pop] = [str(np.random.choice(act_func)) for _ in range(h1_size)]

        # Initialize hidden layer 2 topology (AS LIST!) if needed
        if num_hidden_layers == 2:
            h2_size = np.random.randint(min_h2_size, max_h2_size + 1)
            hidden2_topology[0][pop] = [str(np.random.choice(act_func)) for _ in range(h2_size)]

        # Initialize output topology (AS STRING!)
        output_topology[0][pop] = str(np.random.choice(act_func))

        # Initialize activation parameters (AS LIST!) if optimizing
        if optimize_act_params:
            hp_K_range = config.NN_PARAMS['hp_K_range']
            hp_n_range = config.NN_PARAMS['hp_n_range']
            lp_K_range = config.NN_PARAMS['lp_K_range']
            lp_n_range = config.NN_PARAMS['lp_n_range']

            KH = 10 ** np.random.uniform(hp_K_range[0], hp_K_range[1])
            nH = np.random.randint(hp_n_range[0], hp_n_range[1] + 1)
            KL = 10 ** np.random.uniform(lp_K_range[0], lp_K_range[1])
            nL = np.random.randint(lp_n_range[0], lp_n_range[1] + 1)
            act_func_params[0][pop] = [KH, nH, KL, nL]

        # Initialize positions
        while True:
            # Input nodes
            x_pos = list(np.random.randint(*input_x_range, num_inputs))
            y_pos = list(np.random.randint(*input_y_range, num_inputs))

            # Hidden layer 1 nodes
            nHN1 = len(hidden1_topology[0][pop])
            x_pos.extend(list(np.random.randint(*hidden_x_range, nHN1)))
            y_pos.extend(list(np.random.randint(*hidden_y_range, nHN1)))

            # Hidden layer 2 nodes (if needed)
            if num_hidden_layers == 2:
                nHN2 = len(hidden2_topology[0][pop])
                x_pos.extend(list(np.random.randint(*hidden_x_range, nHN2)))
                y_pos.extend(list(np.random.randint(*hidden_y_range, nHN2)))

            # Output node (fixed position)
            x_pos.append(output_x_fixed)
            y_pos.append(output_y_fixed)

            # Check minimum distance constraint
            if calculate_distance(x_pos, y_pos, min_distance):
                break

        x_positions[0][pop] = x_pos
        y_positions[0][pop] = y_pos


        # Calculate weights from positions
        if num_hidden_layers == 1:
            hidden_sizes = [nHN1]
        else:
            hidden_sizes = [nHN1, nHN2]

        weights[0][pop] = calculate_weights_from_positions(
            x_pos, y_pos, num_inputs, hidden_sizes, config
        )

    # Calculate initial fitness
    if verbose:
        print("Calculating initial fitness...")

    for pop in range(npop):
        # Create network
        if num_hidden_layers == 1:
            hidden_layers = hidden1_topology[0][pop]
        else:
            hidden_layers = [hidden1_topology[0][pop], hidden2_topology[0][pop]]

        act_params = act_func_params[0][pop] if optimize_act_params else None

        network = MLP(num_inputs, hidden_layers, output_topology[0][pop], config, act_params)

        # Calculate fitness
        if num_hidden_layers == 1:
            hidden_sizes = [len(hidden1_topology[0][pop])]
        else:
            hidden_sizes = [len(hidden1_topology[0][pop]), len(hidden2_topology[0][pop])]

        fitness[0, pop] = loss_fn(X, Y, weights[0][pop], network, ndata, num_inputs, hidden_sizes)

    if verbose:
        print(f"Generation 0: Best fitness = {np.min(fitness[0, :]):.6f}")

    # ==========================================================================
    #                    EVOLUTION LOOP
    # ==========================================================================
    for ii in range(1, ngen):
        if verbose:
            print(f"\nGeneration {ii}...")

        # Sort by fitness (lower is better)
        srt = np.argsort(fitness[ii-1, :])

        # Selection - copy top performers using efficient list slicing
        x_positions[ii][0:pop_cut] = [x_positions[ii-1][index].copy() for index in srt[0:pop_cut]]
        x_positions[ii][pop_cut:] = [x_positions[ii-1][index].copy() for index in srt[0:pop_cut]]

        y_positions[ii][0:pop_cut] = [y_positions[ii-1][index].copy() for index in srt[0:pop_cut]]
        y_positions[ii][pop_cut:] = [y_positions[ii-1][index].copy() for index in srt[0:pop_cut]]

        weights[ii][0:pop_cut] = [weights[ii-1][index] for index in srt[0:pop_cut]]
        weights[ii][pop_cut:] = [weights[ii-1][index] for index in srt[0:pop_cut]]

        hidden1_topology[ii][0:pop_cut] = [hidden1_topology[ii-1][index].copy() for index in srt[0:pop_cut]]
        hidden1_topology[ii][pop_cut:] = [hidden1_topology[ii-1][index].copy() for index in srt[0:pop_cut]]

        if num_hidden_layers == 2:
            hidden2_topology[ii][0:pop_cut] = [hidden2_topology[ii-1][index].copy() for index in srt[0:pop_cut]]
            hidden2_topology[ii][pop_cut:] = [hidden2_topology[ii-1][index].copy() for index in srt[0:pop_cut]]

        output_topology[ii][0:pop_cut] = [output_topology[ii-1][index] for index in srt[0:pop_cut]]
        output_topology[ii][pop_cut:] = [output_topology[ii-1][index] for index in srt[0:pop_cut]]

        if optimize_act_params:
            act_func_params[ii][0:pop_cut] = [act_func_params[ii-1][index].copy() for index in srt[0:pop_cut]]
            act_func_params[ii][pop_cut:] = [act_func_params[ii-1][index].copy() for index in srt[0:pop_cut]]

        fitness[ii, 0:pop_cut] = [fitness[ii-1, index] for index in srt[0:pop_cut]]

        # ======================================================================
        #                    MUTATIONS
        # ======================================================================

        # Mutate topology for hidden layer 1
        for jj in range(pop_cut, npop):
            mutation_counter = np.random.uniform(0, 1)
            if mutation_counter < mutation_prob:
                current_size = len(hidden1_topology[ii][jj])
                position = np.random.randint(0, current_size)
                operation = np.random.choice(['add', 'delete', 'modify'])

                if operation == 'add' and current_size < max_h1_size:
                    # Add node - ENSURE IT STAYS AS LIST
                    node_to_add = str(np.random.choice(act_func))
                    hidden1_topology[ii][jj] = np.insert(hidden1_topology[ii][jj], position, node_to_add).tolist()

                    # Add corresponding position
                    new_x = np.random.randint(*new_x_range)
                    new_y = np.random.randint(*new_y_range)
                    insert_pos = num_inputs + position
                    x_positions[ii][jj] = np.insert(x_positions[ii][jj], insert_pos, new_x).tolist()
                    y_positions[ii][jj] = np.insert(y_positions[ii][jj], insert_pos, new_y).tolist()

                elif operation == 'delete' and current_size > min_h1_size:
                    # Delete node - ENSURE IT STAYS AS LIST
                    hidden1_topology[ii][jj] = np.delete(hidden1_topology[ii][jj], position).tolist()

                    # Delete corresponding position
                    del_pos = num_inputs + position
                    x_positions[ii][jj] = np.delete(x_positions[ii][jj], del_pos).tolist()
                    y_positions[ii][jj] = np.delete(y_positions[ii][jj], del_pos).tolist()

                elif operation == 'modify':
                    # Modify activation function
                    hidden1_topology[ii][jj][position] = (
                        'LP' if hidden1_topology[ii][jj][position] == 'HP' else 'HP'
                    )
            else:
                # Mutate POSITION (excluding output node)
                if num_hidden_layers == 1:
                    nHN1 = len(hidden1_topology[ii][jj])
                    total_nodes = num_inputs + nHN1 + 1
                else:
                    nHN1 = len(hidden1_topology[ii][jj])
                    nHN2 = len(hidden2_topology[ii][jj])
                    total_nodes = num_inputs + nHN1 + nHN2 + 1

                ipert = np.random.randint(0, total_nodes - 1)  # Exclude output node
                pos_scale = _anneal_scale(ii, ngen, pos_mut_scale_start, pos_mut_scale_end)
                # choose the valid grid range for this node (input vs hidden) and
                # clip the perturbed coordinate so the larger step cannot push a
                # colony off the physical grid
                xr, yr = (input_x_range, input_y_range) if ipert < num_inputs else (hidden_x_range, hidden_y_range)
                new_x = np.random.normal(loc=x_positions[ii][jj][ipert], scale=pos_scale)
                new_y = np.random.normal(loc=y_positions[ii][jj][ipert], scale=pos_scale)
                x_positions[ii][jj][ipert] = int(np.clip(new_x, xr[0], xr[1]))
                y_positions[ii][jj][ipert] = int(np.clip(new_y, yr[0], yr[1]))

                # Keep output position fixed
                x_positions[ii][jj][-1] = output_x_fixed
                y_positions[ii][jj][-1] = output_y_fixed

        # Mutate topology for hidden layer 2 (if exists)
        if num_hidden_layers == 2:
            for jj in range(pop_cut, npop):
                mutation_counter = np.random.uniform(0, 1)
                if mutation_counter < mutation_prob:
                    current_size = len(hidden2_topology[ii][jj])
                    position = np.random.randint(0, current_size)
                    operation = np.random.choice(['add', 'delete', 'modify'])

                    if operation == 'add' and current_size < max_h2_size:
                        # Add node - ENSURE IT STAYS AS LIST
                        node_to_add = str(np.random.choice(act_func))
                        hidden2_topology[ii][jj] = np.insert(hidden2_topology[ii][jj], position, node_to_add).tolist()

                        # Add corresponding position
                        nHN1 = len(hidden1_topology[ii][jj])
                        new_x = np.random.randint(*new_x_range)
                        new_y = np.random.randint(*new_y_range)
                        insert_pos = num_inputs + nHN1 + position
                        x_positions[ii][jj] = np.insert(x_positions[ii][jj], insert_pos, new_x).tolist()
                        y_positions[ii][jj] = np.insert(y_positions[ii][jj], insert_pos, new_y).tolist()

                    elif operation == 'delete' and current_size > min_h2_size:
                        # Delete node - ENSURE IT STAYS AS LIST
                        hidden2_topology[ii][jj] = np.delete(hidden2_topology[ii][jj], position).tolist()

                        # Delete corresponding position
                        nHN1 = len(hidden1_topology[ii][jj])
                        del_pos = num_inputs + nHN1 + position
                        x_positions[ii][jj] = np.delete(x_positions[ii][jj], del_pos).tolist()
                        y_positions[ii][jj] = np.delete(y_positions[ii][jj], del_pos).tolist()

                    elif operation == 'modify':
                        # Modify activation function
                        hidden2_topology[ii][jj][position] = (
                            'LP' if hidden2_topology[ii][jj][position] == 'HP' else 'HP'
                        )
                else:
                    # Mutate POSITION (excluding output node)
                    nHN1 = len(hidden1_topology[ii][jj])
                    nHN2 = len(hidden2_topology[ii][jj])
                    total_nodes = num_inputs + nHN1 + nHN2 + 1

                    ipert = np.random.randint(0, total_nodes - 1)  # Exclude output node
                    pos_scale = _anneal_scale(ii, ngen, pos_mut_scale_start, pos_mut_scale_end)
                    xr, yr = (input_x_range, input_y_range) if ipert < num_inputs else (hidden_x_range, hidden_y_range)
                    new_x = np.random.normal(loc=x_positions[ii][jj][ipert], scale=pos_scale)
                    new_y = np.random.normal(loc=y_positions[ii][jj][ipert], scale=pos_scale)
                    x_positions[ii][jj][ipert] = int(np.clip(new_x, xr[0], xr[1]))
                    y_positions[ii][jj][ipert] = int(np.clip(new_y, yr[0], yr[1]))

                    # Keep output position fixed
                    x_positions[ii][jj][-1] = output_x_fixed
                    y_positions[ii][jj][-1] = output_y_fixed

        # Mutate output topology
        output_mutation_prob = config.GA_PARAMS['output_mutation_prob']
        for jj in range(pop_cut, npop):
            mutation_counter_output = np.random.uniform(0, 1)
            if mutation_counter_output < output_mutation_prob:
                output_topology[ii][jj] = (
                    'LP' if output_topology[ii][jj] == 'HP' else 'HP'
                )

        # Mutate activation function parameters (if optimizing).
        # K spans several orders of magnitude (K ~ 1e-7), so an additive step
        # would push it out of the operating window. The parameters are mutated
        # on their natural scales instead:
        #   * K is mutated MULTIPLICATIVELY, i.e. in log10 space, and clamped to
        #     the configured hp_K_range / lp_K_range window.
        #   * n is mutated by an integer step of +/-1 and clamped to the
        #     configured hp_n_range / lp_n_range.
        # Indices: 0=KH, 1=nH, 2=KL, 3=nL.
        if optimize_act_params:
            act_param_mutation_prob = config.GA_PARAMS['act_param_mutation_prob']
            k_log_step = config.GA_PARAMS.get('act_param_K_log_step', 0.15)
            hp_K_range = config.NN_PARAMS['hp_K_range']
            hp_n_range = config.NN_PARAMS['hp_n_range']
            lp_K_range = config.NN_PARAMS['lp_K_range']
            lp_n_range = config.NN_PARAMS['lp_n_range']
            for jj in range(pop_cut, npop):
                mutation_counter_act_function = np.random.uniform(0, 1)
                if mutation_counter_act_function < act_param_mutation_prob:
                    ipert = np.random.randint(0, 4)  # which of [KH, nH, KL, nL]
                    params = list(act_func_params[ii][jj])
                    if ipert == 0:      # KH  (log-space multiplicative)
                        new_log = np.log10(params[0]) + np.random.normal(0, k_log_step)
                        new_log = np.clip(new_log, hp_K_range[0], hp_K_range[1])
                        params[0] = 10 ** new_log
                    elif ipert == 1:    # nH  (integer step)
                        params[1] = int(np.clip(params[1] + np.random.choice([-1, 1]),
                                                hp_n_range[0], hp_n_range[1]))
                    elif ipert == 2:    # KL  (log-space multiplicative)
                        new_log = np.log10(params[2]) + np.random.normal(0, k_log_step)
                        new_log = np.clip(new_log, lp_K_range[0], lp_K_range[1])
                        params[2] = 10 ** new_log
                    else:               # nL  (integer step)
                        params[3] = int(np.clip(params[3] + np.random.choice([-1, 1]),
                                                lp_n_range[0], lp_n_range[1]))
                    act_func_params[ii][jj] = params

        # ======================================================================
        #                    RECOMBINATION
        # ======================================================================

        # Recombination for hidden layer 1
        irecomb1_H1 = np.random.choice(range(pop_cut, npop), size=nrecomb, replace=True)
        irecomb2_H1 = np.random.choice(range(pop_cut, npop), size=nrecomb, replace=True)
        for jj in range(nrecomb):
            ntwrk1 = hidden1_topology[ii][irecomb1_H1[jj]][:]
            ntwrk2 = hidden1_topology[ii][irecomb2_H1[jj]][:]
            if len(ntwrk1) + len(ntwrk2) >= 3:
                new_recomb_network1 = np.concatenate((ntwrk1[0:2], ntwrk2[2:]))
            else:
                new_recomb_network1 = np.concatenate((ntwrk1[0:1], ntwrk2[1:]))
            # ENSURE IT STAYS AS LIST
            hidden1_topology[ii][irecomb1_H1[jj]] = [str(x) for x in new_recomb_network1]

        # Recombination for hidden layer 2 (if exists)
        if num_hidden_layers == 2:
            irecomb1_H2 = np.random.choice(range(pop_cut, npop), size=nrecomb, replace=True)
            irecomb2_H2 = np.random.choice(range(pop_cut, npop), size=nrecomb, replace=True)
            for jj in range(nrecomb):
                ntwrk1 = hidden2_topology[ii][irecomb1_H2[jj]][:]
                ntwrk2 = hidden2_topology[ii][irecomb2_H2[jj]][:]
                if len(ntwrk1) + len(ntwrk2) >= 3:
                    new_recomb_network2 = np.concatenate((ntwrk1[0:2], ntwrk2[2:]))
                else:
                    new_recomb_network2 = np.concatenate((ntwrk1[0:1], ntwrk2[1:]))
                # ENSURE IT STAYS AS LIST
                hidden2_topology[ii][irecomb1_H2[jj]] = [str(x) for x in new_recomb_network2]

        # ======================================================================
        #          ADJUST POSITIONS IF TOPOLOGY CHANGED
        # ======================================================================
        for jj in range(pop_cut, npop):
            nHN1 = len(hidden1_topology[ii][jj])
            if num_hidden_layers == 2:
                nHN2 = len(hidden2_topology[ii][jj])
                total_nodes_needed = num_inputs + nHN1 + nHN2 + 1
            else:
                total_nodes_needed = num_inputs + nHN1 + 1

            current_nodes = len(x_positions[ii][jj])

            if current_nodes != total_nodes_needed:
                n_diff = total_nodes_needed - current_nodes

                if n_diff > 0:  # Need to add nodes
                    for _ in range(n_diff):
                        new_x = int(np.random.uniform(*hidden_x_range))
                        new_y = int(np.random.uniform(*hidden_y_range))
                        # Insert before the output node (at position -1)
                        x_positions[ii][jj] = np.insert(x_positions[ii][jj], -1, new_x).tolist()
                        y_positions[ii][jj] = np.insert(y_positions[ii][jj], -1, new_y).tolist()
                else:  # Need to delete nodes
                    n_delete = abs(n_diff)
                    # Valid indices: exclude inputs and output
                    valid_indices = list(range(num_inputs, len(x_positions[ii][jj]) - 1))
                    if len(valid_indices) > 0:
                        delete_indices = np.random.choice(valid_indices, min(n_delete, len(valid_indices)), replace=False)
                        x_positions[ii][jj] = np.delete(x_positions[ii][jj], delete_indices).tolist()
                        y_positions[ii][jj] = np.delete(y_positions[ii][jj], delete_indices).tolist()

            # Ensure output position remains fixed after any modifications
            x_positions[ii][jj][-1] = output_x_fixed
            y_positions[ii][jj][-1] = output_y_fixed
#-----------------------------------------------------------------------
            # ENFORCE MINIMUM DISTANCE CONSTRAINT
            # A position mutation can push two INPUT colonies within
            # min_distance of each other, which re-sampling only the hidden
            # nodes can never repair. The input colonies are therefore
            # re-sampled as well (the output stays fixed), so a valid layout is
            # found in a handful of attempts.
            max_attempts = 2000
            attempt = 0
            while not calculate_distance(x_positions[ii][jj], y_positions[ii][jj], min_distance) and attempt < max_attempts:
                # Re-sample input node positions
                for inp in range(num_inputs):
                    x_positions[ii][jj][inp] = int(np.random.uniform(*input_x_range))
                    y_positions[ii][jj][inp] = int(np.random.uniform(*input_y_range))
                # Re-sample hidden layer 1
                for h in range(nHN1):
                    x_positions[ii][jj][num_inputs + h] = int(np.random.uniform(*hidden_x_range))
                    y_positions[ii][jj][num_inputs + h] = int(np.random.uniform(*hidden_y_range))
                # Re-sample hidden layer 2
                if num_hidden_layers == 2:
                    for h in range(nHN2):
                        x_positions[ii][jj][num_inputs + nHN1 + h] = int(np.random.uniform(*hidden_x_range))
                        y_positions[ii][jj][num_inputs + nHN1 + h] = int(np.random.uniform(*hidden_y_range))
                attempt += 1
            if attempt == max_attempts:
                if verbose:
                    print(f"Warning: Could not satisfy min_distance for individual {jj} in generation {ii} after {max_attempts} attempts.")
#--------------------------------------------------------------------------------------------------------------------------
            # Recalculate weights from positions
            if num_hidden_layers == 1:
                hidden_sizes = [nHN1]
            else:
                hidden_sizes = [nHN1, nHN2]

            weights[ii][jj] = calculate_weights_from_positions(
                x_positions[ii][jj], y_positions[ii][jj], num_inputs, hidden_sizes, config
            )

        # ======================================================================
        #                    RECALCULATE FITNESS
        # ======================================================================
        for jj in range(pop_cut, npop):
            # Create network
            if num_hidden_layers == 1:
                hidden_layers = hidden1_topology[ii][jj]
                hidden_sizes = [len(hidden1_topology[ii][jj])]
            else:
                hidden_layers = [hidden1_topology[ii][jj], hidden2_topology[ii][jj]]
                hidden_sizes = [len(hidden1_topology[ii][jj]), len(hidden2_topology[ii][jj])]

            act_params = act_func_params[ii][jj] if optimize_act_params else None

            network = MLP(num_inputs, hidden_layers, output_topology[ii][jj], config, act_params)

            # Calculate fitness
            fitness[ii, jj] = loss_fn(X, Y, weights[ii][jj], network, ndata, num_inputs, hidden_sizes)

        if verbose:
            best_idx = np.argmin(fitness[ii, :])
            print(f"  Best Fitness: {np.min(fitness[ii, :]):.6f}")
            print(f"  Best Hidden1 Topology: {hidden1_topology[ii][best_idx]}")
            print("Best individual details:", best_idx)
            if num_hidden_layers == 2:
                print(f"  Best Hidden2 Topology: {hidden2_topology[ii][best_idx]}")
            print(f"  Best Output Topology: {output_topology[ii][best_idx]}")

    # ==========================================================================
    #                    EXTRACT RESULTS
    # ==========================================================================
    final_gen = ngen - 1
    srt = np.argsort(fitness[final_gen, :])

    # Best solution - ENSURE ALL ARE PROPER LISTS
    opt_weights = weights[final_gen][srt[0]][:]
    opt_hidden1_topology = list(hidden1_topology[final_gen][srt[0]])
    opt_hidden2_topology = list(hidden2_topology[final_gen][srt[0]]) if num_hidden_layers == 2 else None
    opt_output_topology = output_topology[final_gen][srt[0]]
    opt_x_positions = list(x_positions[final_gen][srt[0]])
    opt_y_positions = list(y_positions[final_gen][srt[0]])
    opt_act_func_params = list(act_func_params[final_gen][srt[0]]) if optimize_act_params else None

    # Top N solutions
    top_n = min(config.OUTPUT_PARAMS['save_top_n'], npop)
    top_solutions = []
    for i in range(top_n):
        idx = srt[i]
        solution = {
            'rank': i + 1,
            'fitness': fitness[final_gen, idx],
            'weights': weights[final_gen][idx][:],
            'hidden1_topology': list(hidden1_topology[final_gen][idx]),
            'hidden2_topology': list(hidden2_topology[final_gen][idx]) if num_hidden_layers == 2 else None,
            'output_topology': output_topology[final_gen][idx],
            'x_positions': list(x_positions[final_gen][idx]),
            'y_positions': list(y_positions[final_gen][idx]),
            'act_func_params': list(act_func_params[final_gen][idx]) if optimize_act_params else None
        }
        top_solutions.append(solution)

    if verbose:
        print(f"\n{'='*70}")
        print("OPTIMIZATION COMPLETE!")
        print(f"{'='*70}")
        print(f"Final best fitness: {fitness[final_gen, srt[0]]:.6f}")
        print(f"Best hidden1 topology: {opt_hidden1_topology}")
        if num_hidden_layers == 2:
            print(f"Best hidden2 topology: {opt_hidden2_topology}")
        print(f"Best output topology: {opt_output_topology}")
        if optimize_act_params:
            print(f"Best activation params: {opt_act_func_params}")
        print(f"Top {top_n} solutions extracted")
        print(f"{'='*70}\n")

    return (opt_weights, opt_hidden1_topology, opt_hidden2_topology, opt_output_topology,
            opt_act_func_params, opt_x_positions, opt_y_positions, top_solutions)