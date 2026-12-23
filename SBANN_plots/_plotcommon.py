import os, importlib.util
def load_config(module_dir):
    p = os.path.join(module_dir, 'config.py')
    spec = importlib.util.spec_from_file_location('cfg_' + os.path.basename(module_dir.rstrip('/')), p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.Config()
