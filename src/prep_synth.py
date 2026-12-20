"""SCBM's correlated-concept synthetic dataset, regenerated per seed with the SCBM repo's own split
(get_synthetic_datasets: train 60% random_state=seed, val/test 20/20 random_state=2*seed)."""
import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location('sd', os.path.join(ROOT, 'src', 'synthetic_dataset.py'))
sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)
generate_synthetic_data_correlated_c = sd.generate_synthetic_data_correlated_c
from sklearn.model_selection import train_test_split
for seed in map(int, sys.argv[1:]):
    X, c, y = generate_synthetic_data_correlated_c(p=1500, n=50000, k=100, seed=seed)
    itr, ivt = train_test_split(np.arange(50000), train_size=0.6, random_state=seed)
    iva, ite = train_test_split(ivt, train_size=0.2 / 0.4, random_state=2 * seed)
    out = {}
    for nm, ii in [('train', itr), ('val', iva), ('test', ite)]:
        out[nm + '_x'] = X[ii].astype(np.float32); out[nm + '_c'] = c[ii].astype(np.uint8); out[nm + '_y'] = y[ii, 0]
    np.savez(f'{ROOT}/data/synth_{seed}.npz', **out)
    print(seed, {k: v.shape for k, v in out.items()}, c.mean(), y.mean(), flush=True)
