# ==============================================================================
# _COMMON.PY - shared helpers for the analysis scripts
# ==============================================================================
# Puts the repository root (the folder that holds GA.py, mlp.py, weights.py,
# loss.py) on sys.path, and loads a given module's Config by folder name.
# ==============================================================================

import os
import sys
import importlib.util

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODULE_DIRS = {
    'logic':   '1_logic_gates_2_inputs',
    'binary':  '2_binary_classifier_4_inputs',
    'kirc':    '3_disease_classifier',
}


def ensure_repo_on_path():
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)


def load_config(module_key):
    """
    Load the Config class instance for a module.
    module_key is one of: 'logic', 'binary', 'kirc' (or a direct folder name).
    """
    ensure_repo_on_path()
    folder = MODULE_DIRS.get(module_key, module_key)
    config_path = os.path.join(REPO_ROOT, folder, 'config.py')
    spec = importlib.util.spec_from_file_location(f'config_{module_key}', config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Config()


def diffusion_length_mm(config):
    """2*sqrt(D t) in millimetres for the given config."""
    D = config.SPATIAL_PARAMS['diff_coefficient']
    t = config.SPATIAL_PARAMS['time_step']
    return 2.0 * (D * t) ** 0.5 * 1e3


def build_data(module_key, config, which=None, ndata=None, csv_file=None):
    """
    Build (X, Y, num_inputs, hidden_sizes, task) for a module, so the noise
    and repeated-run scripts can share one data path.

    module_key : 'logic' | 'binary' | 'kirc'
    which      : gate name (logic, default 'AND') or operation (binary,
                 default 'Prime'); ignored for kirc.
    task       : dict describing how to score predictions
                 {'kind': 'logic'|'kirc', 'on':..., 'off':..., 'thr':...}
    """
    import os
    import numpy as np
    ensure_repo_on_path()
    folder = MODULE_DIRS[module_key]

    if module_key == 'logic':
        import importlib.util
        dg_path = os.path.join(REPO_ROOT, folder, 'data_generator.py')
        spec = importlib.util.spec_from_file_location('dg_logic', dg_path)
        dg = importlib.util.module_from_spec(spec); spec.loader.exec_module(dg)
        gate = which or 'AND'
        n = ndata or config.DATA_PARAMS['default_ndata']
        lo, hi = config.DATA_PARAMS['input_range']
        X = 10 ** np.random.uniform(lo, hi, (n, 2))
        on_c = config.NN_PARAMS['on_cutoff']; off_c = config.NN_PARAMS['off_cutoff']
        Y = dg.get_gate_function(gate)(X, on_c, off_c)
        task = {'kind': 'logic', 'on': on_c, 'off': off_c,
                'thr': (np.log10(on_c) + np.log10(off_c)) / 2.0}
        return X, Y, 2, [config.GA_PARAMS['max_hidden1_size']], task

    if module_key == 'binary':
        import importlib.util
        dg_path = os.path.join(REPO_ROOT, folder, 'data_generator.py')
        spec = importlib.util.spec_from_file_location('dg_bin', dg_path)
        dg = importlib.util.module_from_spec(spec); spec.loader.exec_module(dg)
        op = which or 'Prime'
        n = ndata or config.DATA_PARAMS['ndata']
        on_c = config.NN_PARAMS['on_cutoff']; off_c = config.NN_PARAMS['off_cutoff']
        X, X2 = dg.create_binary_input_matrix(
            n, config.NN_PARAMS['input_on'], config.NN_PARAMS['input_off'])
        Y = dg.get_operation_function(op)(X2, on_c, off_c)
        task = {'kind': 'logic', 'on': on_c, 'off': off_c,
                'thr': (np.log10(on_c) + np.log10(off_c)) / 2.0}
        return X, Y, 4, [config.GA_PARAMS['max_hidden1_size']], task

    if module_key == 'kirc':
        import pandas as pd
        csv_file = csv_file or os.path.join(REPO_ROOT, folder, 'KIRC_Data.csv')
        df = pd.read_csv(csv_file)
        feats = config.DATA_PARAMS['features']; c = 1; cols = []
        for f in feats:
            raw = df[f].values.astype(float)
            lg = np.log10(raw - np.min(raw) + c)
            cols.append((lg - np.min(lg)) / (np.max(lg) - np.min(lg)))
        Xn = np.stack(cols, axis=1)
        rmin = config.NN_PARAMS['rescale_min']; rmax = config.NN_PARAMS['rescale_max']
        X = Xn * (rmax - rmin) + rmin
        Y = (df[config.DATA_PARAMS['target']].str.lower() != 'healthy').astype(int).values
        return X, Y, 3, [config.GA_PARAMS['max_hidden1_size'],
                         config.GA_PARAMS['max_hidden2_size']], {'kind': 'kirc', 'thr': 0.5}

    raise ValueError(module_key)
