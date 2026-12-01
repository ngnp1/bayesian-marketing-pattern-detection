"""Gaussian and Student-t models for one optional change in positive spend.

Change states and dates are marginalized. Only media observations enter the fit.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm, t


@dataclass
class Panel:
    series: list
    channels: list
    channel_idx: np.ndarray
    markets: list
    scale: np.ndarray
    train_y: np.ndarray
    test_y: np.ndarray
    train_x: np.ndarray
    test_x: np.ndarray
    train_dates: np.ndarray
    test_dates: np.ndarray
    tau: np.ndarray


def design_matrix(day, n_train=140):
    """Weekly sine/cosine terms and a scaled linear trend."""
    day = np.asarray(day)
    return np.column_stack((np.sin(2*np.pi*day/7),
                            np.cos(2*np.pi*day/7), day/(n_train-1)-0.5))


def load_panel(path: str | Path) -> Panel:
    frame = pd.read_csv(path)
    required = {'date', 'day', 'market', 'channel', 'series', 'spend', 'split'}
    if not required.issubset(frame):
        raise ValueError(f'Missing columns: {required - set(frame)}')
    if frame.duplicated(['series', 'day']).any():
        raise ValueError('Duplicate series/day observations')
    if not np.isfinite(frame.spend).all() or (frame.spend <= 0).any():
        raise ValueError('Models require finite positive spend; zeros need a hurdle model')
    names = sorted(frame.series.unique())
    info = frame.drop_duplicates('series').set_index('series').loc[names]
    channels = sorted(info.channel.unique())
    cidx = np.array([channels.index(c) for c in info.channel])
    calibration = frame[frame.split == 'calibration']
    scale = calibration.groupby('series').spend.median().reindex(names).to_numpy()
    expected_days = np.arange(-28, 0)
    valid_calibration = all(np.array_equal(np.sort(calibration.loc[calibration.series == s, 'day']), expected_days)
                            for s in names)
    if not valid_calibration or not np.isfinite(scale).all():
        raise ValueError('Each series requires 28 separate calibration days')
    matrices, days, dates = [], [], []
    for split in ['train', 'test']:
        sub = frame[frame.split == split]
        wide = sub.pivot(index='series', columns='day', values='spend').reindex(names)
        if wide.isna().any().any():
            raise ValueError(f'Incomplete {split} panel')
        matrices.append(np.log(wide.to_numpy()/scale[:, None]))
        days.append(wide.columns.to_numpy())
        dates.append(sub.drop_duplicates('day').set_index('day').loc[wide.columns, 'date'].to_numpy())
    n = len(days[0])
    if not np.array_equal(days[0], np.arange(n)):
        raise ValueError('Training days must be consecutive, starting at zero')
    if not np.array_equal(days[1], np.arange(n, n+len(days[1]))):
        raise ValueError('Test days must directly follow training days')
    # All internal dates are allowed; duration restrictions apply to alerts.
    return Panel(names, channels, cidx, info.market.tolist(), scale,
                 *matrices, design_matrix(days[0], n), design_matrix(days[1], n),
                 *dates, np.arange(1, n))


def prior_settings(wide=False):
    return dict(alpha=0.8 if wide else 0.5,
                delta=0.8 if wide else 0.5,
                beta=np.array([0.30, 0.30, 0.40] if wide else [0.15, 0.15, 0.20]),
                sigma=0.7 if wide else 0.35,
                p_a=1.0, p_b=1.0 if wide else 4.0)


def build_model(panel: Panel, family='normal', wide=False):
    """Marginalize the null state and all candidate change dates."""
    import pymc as pm
    import pytensor.tensor as pt
    if family not in {'normal', 'student'}:
        raise ValueError(f'Unknown likelihood: {family}')
    pr = prior_settings(wide)
    coords = {'series': panel.series, 'channel': panel.channels,
              'predictor': ['weekly_sin', 'weekly_cos', 'trend']}
    with pm.Model(coords=coords) as model:
        # The final level has prior N(0,a^2) under no change and
        # N(delta,a^2) under a change. Correct the latter below.
        level = pm.Normal('level', 0, pr['alpha'], dims='series')
        delta = pm.Normal('delta', 0, pr['delta'], dims='series')
        beta = pm.Normal('beta', 0, pr['beta'], dims=('channel', 'predictor'))
        sigma = pm.HalfNormal('sigma', pr['sigma'], dims='channel')
        p = pm.Beta('p', pr['p_a'], pr['p_b'])
        # Indicator-matrix indexing avoids scatter gradients in the sampler.
        channel_map = np.eye(len(panel.channels))[panel.channel_idx]
        mu = level[:, None] + pt.dot(pt.dot(channel_map, beta), panel.train_x.T)
        sig = pt.dot(channel_map, sigma)[:, None]
        if family == 'normal':
            before = pm.logp(pm.Normal.dist(mu=mu-delta[:, None], sigma=sig), panel.train_y)
            after = pm.logp(pm.Normal.dist(mu=mu, sigma=sig), panel.train_y)
        else:
            before = pm.logp(pm.StudentT.dist(nu=4, mu=mu-delta[:, None], sigma=sig), panel.train_y)
            after = pm.logp(pm.StudentT.dist(nu=4, mu=mu, sigma=sig), panel.train_y)
        # Prefix column k contains days 0,...,k-1. A change at tau affects tau.
        zero = pt.zeros((len(panel.series), 1))
        pre = pt.concatenate([zero, pt.cumsum(before, axis=1)], axis=1)
        post = pt.concatenate([zero, pt.cumsum(after, axis=1)], axis=1)
        lp_null = pt.log1p(-p) + post[:, -1]
        if np.array_equal(panel.tau, np.arange(1, panel.train_y.shape[1])):
            at_date = pre[:, 1:-1] - post[:, 1:-1]
        else:
            at_date = pre[:, panel.tau] - post[:, panel.tau]
        prior_correction = (pm.logp(pm.Normal.dist(0, pr['alpha']), level-delta)
                            - pm.logp(pm.Normal.dist(0, pr['alpha']), level))
        lp_change = (pt.log(p) - np.log(len(panel.tau)) + at_date
                     + post[:, -1, None] + prior_correction[:, None])
        lp_change_sum = pm.math.logsumexp(lp_change, axis=1)
        lp_series = pt.logaddexp(lp_null, lp_change_sum)
        pm.Potential('marginal_likelihood', lp_series.sum())
        pm.Deterministic('change_weight', pt.exp(lp_change_sum-lp_series), dims='series')
    return model


def log_density(y, mu, sigma, family):
    """Log densities for the two observation models."""
    if family == 'normal':
        return norm.logpdf(y, loc=mu, scale=sigma)
    if family == 'student':
        return t.logpdf(y, df=4, loc=mu, scale=sigma)
    raise ValueError(f'Unknown likelihood: {family}')


def component_loglik(y, mu, delta, sigma, tau, family):
    """Return log likelihoods for null and each date, without mixing priors.

    Leading dimensions may include posterior draws. Final dimensions are
    series and time; delta and sigma end in series.
    """
    before = log_density(y, mu, sigma[..., None], family)
    after = log_density(y, mu+delta[..., None], sigma[..., None], family)
    zero = np.zeros(before.shape[:-1]+(1,))
    pre = np.concatenate((zero, np.cumsum(before, axis=-1)), axis=-1)
    post = np.concatenate((zero, np.cumsum(after, axis=-1)), axis=-1)
    return pre[..., -1], pre[..., tau]+post[..., -1, None]-post[..., tau]


def state_weights(panel, draws, family, wide=False):
    """P(z=0 or z=1,tau=k | training observations, continuous parameters)."""
    mu = draws['level'][..., None] + np.einsum('sgp,tp->sgt', draws['beta'][:, panel.channel_idx], panel.train_x)
    sigma = draws['sigma'][:, panel.channel_idx]
    _, lk = component_loglik(panel.train_y, mu-draws['delta'][..., None],
                             draws['delta'], sigma, panel.tau, family)
    l0 = log_density(panel.train_y, mu, sigma[..., None], family).sum(axis=-1)
    alpha_scale = prior_settings(wide)['alpha']
    correction = (norm.logpdf(draws['level']-draws['delta'], 0, alpha_scale)
                  - norm.logpdf(draws['level'], 0, alpha_scale))
    p = draws['p'][:, None]
    logw = np.concatenate((np.log1p(-p)[..., None]+l0[..., None],
                           np.log(p)[..., None]-np.log(len(panel.tau))+lk+correction[..., None]), axis=-1)
    logw -= logsumexp(logw, axis=-1, keepdims=True)
    return np.exp(logw)


def extract_draws(idata):
    result = {}
    for name in ['level', 'delta', 'beta', 'sigma', 'p']:
        da = idata.posterior[name].stack(sample=('chain', 'draw'))
        result[name] = da.transpose('sample', ...).values
    return result
