"""Fit one model. Run as python -m src.fit from the project directory."""
import argparse
import json
import platform
import time
from pathlib import Path

import arviz as az
import numpy as np
import pymc as pm

from .models import load_panel, build_model


def fit(family, wide=False, draws=None, tune=2000, chains=4, seed=None,
        target_accept=.95, low_rank=False, output_suffix=''):
    panel = load_panel('data/media.csv')
    name = family + ('_wide' if wide else '')
    if draws is None:
        draws = 8000 if family == 'normal' else 4000
    if seed is None:
        seed = {'normal': 73931, 'student': 73932,
                'normal_wide': 73933, 'student_wide': 73934}[name]
    out = Path('results') / (name + output_suffix)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(panel, family, wide)
    started = time.perf_counter()
    sampler_options = {'maxdepth': 12, 'low_rank_modified_mass_matrix': low_rank}
    if low_rank:
        sampler_options.update(mass_matrix_eigval_cutoff=3.0, mass_matrix_gamma=1e-5)
    with model:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=min(chains, 4),
                          random_seed=seed, nuts_sampler='nutpie', target_accept=target_accept,
                          nuts_sampler_kwargs=sampler_options,
                          progressbar=False)
    elapsed = time.perf_counter()-started
    idata.to_netcdf(out/'posterior.nc')
    variables = ['level', 'delta', 'beta', 'sigma', 'p', 'change_weight']
    summary = az.summary(idata, var_names=variables, round_to='none')
    summary.to_csv(out/'parameter_summary.csv')
    free = summary.loc[~summary.index.str.startswith('change_weight')]
    derived = summary.loc[summary.index.str.startswith('change_weight')]
    stats = idata.sample_stats
    depth_key = next((k for k in ['tree_depth', 'depth'] if k in stats), None)
    diverge_key = next((k for k in ['diverging', 'divergence'] if k in stats), None)
    metrics = {
        'model': name, 'family': family, 'wide_prior': wide,
        'parameterization': 'final_regime_level',
        'chains': chains, 'draws_per_chain': draws, 'warmup_per_chain': tune,
        'seed': seed, 'target_accept': target_accept, 'max_treedepth_setting': 12,
        'low_rank_mass_matrix': low_rank,
        'mass_matrix_eigval_cutoff': 3.0 if low_rank else None,
        'mass_matrix_gamma': 1e-5 if low_rank else None,
        'max_rhat': float(summary.r_hat.max()),
        'min_bulk_ess': float(summary.ess_bulk.min()),
        'min_tail_ess': float(summary.ess_tail.min()),
        'free_max_rhat': float(free.r_hat.max()),
        'free_min_bulk_ess': float(free.ess_bulk.min()),
        'free_min_tail_ess': float(free.ess_tail.min()),
        'derived_finite_max_rhat': float(derived.r_hat.max()),
        'constant_change_weights': int(derived.r_hat.isna().sum()),
        'constant_change_weight_names': derived.loc[derived.r_hat.isna()].index.tolist(),
        'divergences': int(stats[diverge_key].sum()) if diverge_key else None,
        'max_tree_depth': int(stats[depth_key].max()) if depth_key else None,
        'treedepth_hits': int((stats[depth_key] >= 12).sum()) if depth_key else None,
        'min_bfmi': float(np.min(az.bfmi(idata))),
        'runtime_seconds': elapsed,
        'python': platform.python_version(), 'pymc': pm.__version__, 'arviz': az.__version__,
        'sample_stats_names': list(stats.data_vars),
    }
    (out/'diagnostics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--family', choices=['normal', 'student'], required=True)
    parser.add_argument('--wide', action='store_true')
    parser.add_argument('--draws', type=int)
    parser.add_argument('--tune', type=int, default=2000)
    parser.add_argument('--chains', type=int, default=4)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--target-accept', type=float, default=.95)
    parser.add_argument('--low-rank', action='store_true')
    parser.add_argument('--output-suffix', default='')
    args = parser.parse_args()
    fit(**vars(args))
