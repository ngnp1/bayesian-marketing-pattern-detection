"""Evaluate all four fits; event truth is used only for scoring detections.

Future scores sum marginal daily log densities, with uncertainty across series.
Run `python -m src.evaluate`, then `python -m src.figures`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .models import extract_draws, load_panel, log_density, prior_settings, state_weights


MODELS = ("normal", "student", "normal_wide", "student_wide")
LOWER_RATIO, UPPER_RATIO = 0.8, 1.2
MIN_SEGMENT, ALERT_PROBABILITY = 28, 0.95


def weighted_quantiles(values, weights, probabilities=(0.05, 0.5, 0.95)):
    """Inverse empirical CDF, preserving the exact point mass at no change."""
    values, weights = np.asarray(values), np.asarray(weights)
    good = weights > 0
    if not good.any():
        return np.full(len(probabilities), np.nan)
    order = np.argsort(values[good], kind="stable")
    values, weights = values[good][order], weights[good][order]
    cdf = np.cumsum(weights) / weights.sum()
    return values[np.minimum(np.searchsorted(cdf, probabilities, side="left"), len(values) - 1)]


def subset_draws(draws, selection):
    return {key: value[selection] for key, value in draws.items()}


def sample_states(weights, rng):
    """Sample one coherent null/date state per posterior draw and series."""
    u = rng.random(weights.shape[:-1])
    sampled = (np.cumsum(weights, axis=-1) < u[..., None]).sum(axis=-1)
    return np.minimum(sampled, weights.shape[-1] - 1)


def normal_or_t_noise(shape, family, rng):
    return rng.normal(size=shape) if family == "normal" else rng.standard_t(4, size=shape)


def probability_mcse(chains):
    """ArviZ mean MCSE with stable arithmetic for probabilities near one."""
    result = np.zeros(chains.shape[-1])
    variable = np.ptp(chains, axis=(0, 1)) > 1e-12
    if variable.any():
        values = chains[..., variable]
        center = values.mean(axis=(0, 1))
        scale = values.std(axis=(0, 1), ddof=1)
        # Standardization avoids cancellation near one; rescale the MCSE below.
        standardized = (values - center) / scale
        derived = az.from_dict(posterior={"probability": standardized})
        result[variable] = az.mcse(derived, var_names=["probability"], method="mean").probability.values * scale
    return result


def log_score_influence(conditional_log_density, predictive_log_density):
    """Log-score derivative with respect to posterior draw weights.

    Summing before estimating MCSE retains covariance across days and series.
    """
    ratios = np.exp(conditional_log_density - predictive_log_density)
    return (ratios - 1).sum(axis=tuple(range(1, ratios.ndim)))


def forecast_score_mcse(panel, draws, family, predictive_log_density, chains, batch_size):
    """Delta-method MCSE of the log score, accounting for autocorrelation.

    This measures Monte Carlo error, not variation between future datasets.
    It does not correct finite-draw log bias or diagnose unexplored regions.
    """
    samples = len(draws["p"])
    if samples // chains < 4:
        # A chain MCSE needs at least four draws per chain.
        return float("nan")
    influence = np.empty(samples)
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        current = subset_draws(draws, slice(start, stop))
        mu = current["level"][..., None] + np.einsum(
            "sgp,tp->sgt", current["beta"][:, panel.channel_idx], panel.test_x)
        sigma = current["sigma"][:, panel.channel_idx, None]
        densities = log_density(panel.test_y, mu, sigma, family)
        influence[start:stop] = log_score_influence(densities, predictive_log_density)
    scale = influence.std(ddof=1)
    if scale < 1e-12:
        return 0.0
    standardized = (influence - influence.mean()) / scale
    idata = az.from_dict(posterior={"score_influence": standardized.reshape(chains, samples // chains)})
    return float(az.mcse(idata, var_names=["score_influence"], method="mean").score_influence.values * scale)


def residual_statistics(residuals):
    """Residual spread, tails, extremes, and lag-one correlation."""
    flattened = residuals.reshape(residuals.shape[0], -1)
    centered = residuals - residuals.mean(axis=-1, keepdims=True)
    left, right = centered[..., :-1], centered[..., 1:]
    denominator = np.sqrt((left * left).sum(axis=-1) * (right * right).sum(axis=-1))
    acf = np.divide((left * right).sum(axis=-1), denominator,
                    out=np.zeros_like(denominator), where=denominator > 0)
    quantiles = np.quantile(flattened, [0.05, 0.95], axis=1)
    return {
        "central_90_width": quantiles[1] - quantiles[0],
        "fraction_abs_residual_gt_0.5": (np.abs(flattened) > 0.5).mean(axis=1),
        "maximum_abs_residual": np.abs(flattened).max(axis=1),
        "mean_lag1_residual_correlation": acf.mean(axis=1),
    }


def posterior_predictive_checks(panel, draws, family, model, rng, repetitions=1000, wide=False):
    total = len(draws["p"])
    selected = rng.choice(total, min(repetitions, total), replace=False)
    thin = subset_draws(draws, selected)
    weights = state_weights(panel, thin, family, wide=wide)
    states = sample_states(weights, rng)
    changed = states > 0
    tau = panel.tau[np.maximum(states - 1, 0)]
    base_train = thin["level"][..., None] + np.einsum(
        "sgp,tp->sgt", thin["beta"][:, panel.channel_idx], panel.train_x)
    before_change = np.arange(panel.train_y.shape[1]) < tau[..., None]
    mu = base_train - thin["delta"][..., None] * changed[..., None] * before_change
    sigma = thin["sigma"][:, panel.channel_idx, None]
    replicated = mu + sigma * normal_or_t_noise(mu.shape, family, rng)
    observed_stats = residual_statistics(panel.train_y[None, ...] - mu)
    replicated_stats = residual_statistics(replicated - mu)
    rows = []
    for name, observed in observed_stats.items():
        replicate = replicated_stats[name]
        rows.append({
            "model": model, "statistic": name, "repetitions": len(selected),
            "observed_median": float(np.median(observed)),
            "observed_q05": float(np.quantile(observed, 0.05)),
            "observed_q95": float(np.quantile(observed, 0.95)),
            "replicated_median": float(np.median(replicate)),
            "replicated_q05": float(np.quantile(replicate, 0.05)),
            "replicated_q95": float(np.quantile(replicate, 0.95)),
            "posterior_predictive_p": float(np.mean(replicate >= observed)),
        })
    test_mu = thin["level"][..., None] + np.einsum(
        "sgp,tp->sgt", thin["beta"][:, panel.channel_idx], panel.test_x)
    # All candidate onsets precede the future block; level is its location.
    test_y = test_mu + sigma * normal_or_t_noise(test_mu.shape, family, rng)
    arrays = {
        "train_mu_quantiles": np.quantile(mu, [0.05, 0.5, 0.95], axis=0),
        "train_predictive_quantiles": np.quantile(replicated, [0.05, 0.5, 0.95], axis=0),
        "test_predictive_quantiles": np.quantile(test_y, [0.05, 0.5, 0.95], axis=0),
        "test_mu_quantiles": np.quantile(test_mu, [0.05, 0.5, 0.95], axis=0),
    }
    return rows, arrays


def prior_predictive_checks(panel, family, wide, model, rng, repetitions=1000):
    """Simulate full panels from the priors, including no-change states."""
    prior = prior_settings(wide)
    n, groups, channels = repetitions, len(panel.series), len(panel.channels)
    alpha = rng.normal(0, prior["alpha"], (n, groups))
    delta = rng.normal(0, prior["delta"], (n, groups))
    beta = rng.normal(0, prior["beta"], (n, channels, 3))
    sigma = np.abs(rng.normal(0, prior["sigma"], (n, channels)))
    p = rng.beta(prior["p_a"], prior["p_b"], n)
    changed = rng.random((n, groups)) < p[:, None]
    tau = rng.choice(panel.tau, (n, groups))
    mu = alpha[..., None] + np.einsum("sgp,tp->sgt", beta[:, panel.channel_idx], panel.train_x)
    mu += delta[..., None] * changed[..., None] * (np.arange(panel.train_y.shape[1]) >= tau[..., None])
    predictive = mu + sigma[:, panel.channel_idx, None] * normal_or_t_noise(mu.shape, family, rng)
    pointwise = np.quantile(predictive, [0.005, 0.05, 0.5, 0.95, 0.995], axis=0)
    pooled99 = np.quantile(predictive, [0.005, 0.995])
    effect99 = np.exp(np.quantile(delta, [0.005, 0.995]))
    effect95 = np.exp(np.quantile(delta, [0.025, 0.975]))
    row = {
        "model": model, "repetitions": repetitions,
        "probability_ratio_lt_0.1": float(np.mean(predictive < np.log(0.1))),
        "probability_ratio_gt_10": float(np.mean(predictive > np.log(10))),
        "probability_ratio_outside_0.1_to_10": float(np.mean(np.abs(predictive) > np.log(10))),
        "pooled_ratio_q005": float(np.exp(pooled99[0])),
        "pooled_ratio_q995": float(np.exp(pooled99[1])),
        "median_pointwise_ratio_q005": float(np.median(np.exp(pointwise[0]))),
        "median_pointwise_ratio_q995": float(np.median(np.exp(pointwise[-1]))),
        "pointwise_ratio_q005_min": float(np.exp(pointwise[0].min())),
        "pointwise_ratio_q995_max": float(np.exp(pointwise[-1].max())),
        "conditional_step_ratio_q005": float(effect99[0]),
        "conditional_step_ratio_q995": float(effect99[1]),
        "conditional_step_ratio_q025": float(effect95[0]),
        "conditional_step_ratio_q975": float(effect95[1]),
        "prior_mean_change_probability": float(prior["p_a"] / (prior["p_a"] + prior["p_b"])),
    }
    # These are medians of pointwise bounds, not simultaneous bands.
    return row, {"prior_pointwise_log_quantiles_median_series": np.median(pointwise, axis=1)}


def evaluate_posterior(panel, draws, family, model, rng, batch_size=250, repetitions=1000, chains=4, wide=False):
    """Construct event summaries and future predictions from media only."""
    samples, groups = len(draws["p"]), len(panel.series)
    if samples % chains:
        raise ValueError("Posterior sample count must be divisible by chains.")
    draws_per_chain = samples // chains
    eligible = (panel.tau >= MIN_SEGMENT) & (panel.tau <= panel.train_y.shape[1] - MIN_SEGMENT)
    q = np.empty((samples, groups))
    material_per_draw = np.empty_like(q)
    up_per_draw = np.empty_like(q)
    down_per_draw = np.empty_like(q)
    date_up = np.zeros((groups, len(panel.tau)))
    date_down = np.zeros_like(date_up)
    predictive_sum = np.full(panel.test_y.shape, -np.inf)
    chain_predictive_sum = np.full((chains,) + panel.test_y.shape, -np.inf)
    expected_log_location_sum = np.zeros_like(panel.test_y)
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        current = subset_draws(draws, slice(start, stop))
        weights = state_weights(panel, current, family, wide=wide)
        # Sum changed-state weights to avoid cancellation when the null is near one.
        q[start:stop] = np.clip(weights[..., 1:].sum(axis=-1), 0, 1)
        directional_up = current["delta"] > np.log(UPPER_RATIO)
        directional_down = current["delta"] < np.log(LOWER_RATIO)
        interior_weight = weights[..., 1:][..., eligible].sum(axis=-1)
        up_per_draw[start:stop] = interior_weight * directional_up
        down_per_draw[start:stop] = interior_weight * directional_down
        material_per_draw[start:stop] = up_per_draw[start:stop] + down_per_draw[start:stop]
        date_up += (weights[..., 1:] * directional_up[..., None] * eligible).sum(axis=0)
        date_down += (weights[..., 1:] * directional_down[..., None] * eligible).sum(axis=0)
        final_mu = current["level"][..., None] + np.einsum(
            "sgp,tp->sgt", current["beta"][:, panel.channel_idx], panel.test_x)
        sig = current["sigma"][:, panel.channel_idx, None]
        conditional_density = log_density(panel.test_y, final_mu, sig, family)
        predictive_sum = np.logaddexp(predictive_sum, logsumexp(conditional_density, axis=0))
        chain_numbers = np.arange(start, stop) // draws_per_chain
        for chain in np.unique(chain_numbers):
            chain_predictive_sum[chain] = np.logaddexp(
                chain_predictive_sum[chain], logsumexp(conditional_density[chain_numbers == chain], axis=0))
        expected_log_location_sum += final_mu.sum(axis=0)
    date_up /= samples
    date_down /= samples
    p_up, p_down = np.clip(date_up.sum(axis=1), 0, 1), np.clip(date_down.sum(axis=1), 0, 1)
    # extract_draws uses chain-major order. Check material and directional MCSE.
    probability_chains = material_per_draw.reshape(chains, samples // chains, groups)
    chain_mean_range = np.ptp(probability_chains.mean(axis=1), axis=0)
    material_mcse = probability_mcse(probability_chains)
    selected_direction_draws = np.where(p_up >= p_down, up_per_draw, down_per_draw)
    direction_chains = selected_direction_draws.reshape(chains, samples // chains, groups)
    direction_chain_range = np.ptp(direction_chains.mean(axis=1), axis=0)
    direction_mcse = probability_mcse(direction_chains)
    rows = []
    for index, series in enumerate(panel.series):
        change_probability = q[:, index]
        effect_values = np.r_[0.0, draws["delta"][:, index]]
        effect_weights = np.r_[np.sum(1 - change_probability), change_probability]
        lower, median, upper = weighted_quantiles(effect_values, effect_weights)
        direction = "up" if p_up[index] >= p_down[index] else "down"
        direction_probability = max(p_up[index], p_down[index])
        alert = direction_probability >= ALERT_PROBABILITY
        date_mass = date_up[index] if direction == "up" else date_down[index]
        date_quantiles = weighted_quantiles(panel.tau, date_mass) if alert else [np.nan] * 3
        rows.append({
            "model": model, "series": series, "market": panel.markets[index],
            "channel": panel.channels[panel.channel_idx[index]],
            "p_change": float(change_probability.mean()),
            "p_material": float(np.clip(p_up[index] + p_down[index], 0, 1)),
            "p_up": float(p_up[index]), "p_down": float(p_down[index]),
            "p_material_mcse": float(material_mcse[index]),
            "p_material_chain_mean_range": float(chain_mean_range[index]),
            "p_alert_direction": float(direction_probability),
            "p_alert_direction_mcse": float(direction_mcse[index]),
            "p_alert_direction_chain_mean_range": float(direction_chain_range[index]),
            "alert": bool(alert), "alert_direction": direction if alert else "none",
            "effective_log_effect_mean": float(np.mean(change_probability * draws["delta"][:, index])),
            "effective_ratio_mean": float(np.mean(1 - change_probability + change_probability * np.exp(draws["delta"][:, index]))),
            "effective_ratio_q05": float(np.exp(lower)),
            "effective_ratio_median": float(np.exp(median)),
            "effective_ratio_q95": float(np.exp(upper)),
            "conditional_tau_q05": float(date_quantiles[0]),
            "conditional_tau_median": float(date_quantiles[1]),
            "conditional_tau_q95": float(date_quantiles[2]),
        })
    ppc_rows, arrays = posterior_predictive_checks(panel, draws, family, model, rng, repetitions, wide=wide)
    predictive_log_density = predictive_sum - np.log(samples)
    chain_predictive_log_density = chain_predictive_sum - np.log(draws_per_chain)
    chain_total_scores = chain_predictive_log_density.sum(axis=(1, 2))
    predicted_log_mean = expected_log_location_sum / samples
    coverage = (panel.test_y >= arrays["test_predictive_quantiles"][0]) & (
        panel.test_y <= arrays["test_predictive_quantiles"][2])
    scores = pd.DataFrame({
        "model": model, "series": panel.series,
        "log_predictive_density_sum": predictive_log_density.sum(axis=1),
        "log_predictive_density_per_day": predictive_log_density.mean(axis=1),
        "log_rmse": np.sqrt(np.mean((panel.test_y - predicted_log_mean) ** 2, axis=1)),
        "predictive_90_coverage": coverage.mean(axis=1),
        "predictive_90_mean_log_width": (arrays["test_predictive_quantiles"][2] - arrays["test_predictive_quantiles"][0]).mean(axis=1),
        "test_days": panel.test_y.shape[1],
    })
    forecast = {
        "log_predictive_density_sum": float(predictive_log_density.sum()),
        "log_score_mcse": forecast_score_mcse(
            panel, draws, family, predictive_log_density, chains, batch_size),
        "log_predictive_density_per_observation": float(predictive_log_density.mean()),
        "log_rmse": float(np.sqrt(np.mean((panel.test_y - predicted_log_mean) ** 2))),
        "predictive_90_coverage": float(coverage.mean()),
        "predictive_90_mean_log_width": float((arrays["test_predictive_quantiles"][2] - arrays["test_predictive_quantiles"][0]).mean()),
        "observations": int(panel.test_y.size),
        "chain_log_predictive_density_sum": chain_total_scores.tolist(),
        "chain_log_score_range": float(np.ptp(chain_total_scores)),
    }
    arrays["test_log_predictive_density"] = predictive_log_density
    arrays["test_predicted_log_mean"] = predicted_log_mean
    arrays["posterior_date_up_mass"] = date_up
    arrays["posterior_date_down_mass"] = date_down
    return pd.DataFrame(rows), scores, forecast, ppc_rows, arrays


def baseline_detector(panel):
    """Fixed 28-day before/after median contrasts, without using truth."""
    rows = []
    candidates = panel.tau[(panel.tau >= MIN_SEGMENT) & (panel.tau <= panel.train_y.shape[1] - MIN_SEGMENT)]
    for index, series in enumerate(panel.series):
        # Median on spend scale, then log ratio; no dependence on normalization.
        relative_spend = np.exp(panel.train_y[index])
        contrasts = np.array([np.log(np.median(relative_spend[t:t + MIN_SEGMENT]) /
                                    np.median(relative_spend[t - MIN_SEGMENT:t])) for t in candidates])
        chosen = int(np.argmax(np.abs(contrasts)))
        ratio = float(np.exp(contrasts[chosen]))
        alert = ratio < LOWER_RATIO or ratio > UPPER_RATIO
        rows.append({"model": "rolling_median", "series": series, "estimated_ratio": ratio,
                     "alert": bool(alert), "estimated_tau": int(candidates[chosen]),
                     "alert_direction": ("up" if ratio > UPPER_RATIO else "down") if alert else "none"})
    return pd.DataFrame(rows)


def detection_metrics(events, truth, baseline=False):
    merged = events.merge(truth[["series", "has_change", "tau", "ratio", "group"]],
                          on="series", validate="one_to_one")
    material = merged.has_change & ((merged.ratio < LOWER_RATIO) | (merged.ratio > UPPER_RATIO)) & merged.tau.between(28, 112)
    alert = merged.alert.astype(bool)
    true_positive, false_positive = int((alert & material).sum()), int((alert & ~material).sum())
    false_negative, true_negative = int((~alert & material).sum()), int((~alert & ~material).sum())
    correct_direction = ((merged.alert_direction == "up") & (merged.ratio > 1)) | (
        (merged.alert_direction == "down") & (merged.ratio < 1))
    tau = merged.estimated_tau if baseline else merged.conditional_tau_median
    timing_errors = (tau[alert & material] - merged.loc[alert & material, "tau"]).abs()
    metrics = {
        "alerts": int(alert.sum()), "true_material_events": int(material.sum()),
        "true_positives": true_positive, "false_positives": false_positive,
        "false_negatives": false_negative, "true_negatives": true_negative,
        "precision": true_positive / int(alert.sum()) if alert.any() else None,
        "recall": true_positive / int(material.sum()),
        "correct_direction_true_alerts": int((alert & material & correct_direction).sum()),
        "median_abs_timing_error_days": float(timing_errors.median()) if len(timing_errors) else None,
        "alert_series": merged.loc[alert, "series"].tolist(),
        "false_positive_series": merged.loc[alert & ~material, "series"].tolist(),
        "false_negative_series": merged.loc[~alert & material, "series"].tolist(),
        "by_group": {
            group: {"series": int(mask.sum()), "alerts": int((alert & mask).sum()),
                    "true_positives": int((alert & material & mask).sum()),
                    "false_positives": int((alert & ~material & mask).sum()),
                    "false_negatives": int((~alert & material & mask).sum())}
            for group in ("null", "small", "moderate", "large")
            for mask in [merged.group == group]
        },
    }
    if not baseline:
        effect_covered = (merged.ratio >= merged.effective_ratio_q05) & (merged.ratio <= merged.effective_ratio_q95)
        date_covered = (merged.tau >= merged.conditional_tau_q05) & (merged.tau <= merged.conditional_tau_q95)
        metrics.update({
            "brier_score_material": float(np.mean((merged.p_material - material.astype(float)) ** 2)),
            "material_effect_intervals_covered": int((effect_covered & material).sum()),
            "material_effect_interval_coverage": float(effect_covered[material].mean()),
            "true_alert_date_intervals_covered": int((date_covered & alert & material).sum()),
            "true_alert_date_interval_coverage": float(date_covered[alert & material].mean()) if true_positive else None,
            "mean_p_material_null": float(merged.loc[merged.group == "null", "p_material"].mean()),
            "mean_p_material_small": float(merged.loc[merged.group == "small", "p_material"].mean()),
        })
    merged["true_material"] = material
    merged["detection_status"] = np.select([alert & material, alert & ~material, ~alert & material],
                                            ["true_positive", "false_positive", "false_negative"], default="true_negative")
    return metrics, merged


def compare_forecasts(scores_a, scores_b):
    """Paired A-minus-B series score difference, with series as the unit."""
    a = scores_a.set_index("series").log_predictive_density_sum
    b = scores_b.set_index("series").log_predictive_density_sum.reindex(a.index)
    differences = a - b
    return {
        "difference_total": float(differences.sum()),
        "standard_error_series_blocks": float(np.sqrt(len(differences) * differences.var(ddof=1))),
        "difference_per_observation": float(differences.sum() / (scores_a.test_days.sum())),
        "series_with_positive_difference": int((differences > 0).sum()),
        "series": len(differences),
    }


def native(value):
    if isinstance(value, dict):
        return {key: native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(item) for item in value]
    if isinstance(value, np.ndarray):
        return native(value.tolist())
    if isinstance(value, np.generic):
        return native(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=618743)
    args = parser.parse_args()
    results = Path("results")
    diagnostics = []
    for name in MODELS:
        path = results / name / "diagnostics.json"
        if not path.exists():
            raise FileNotFoundError(f"Final fit not available: {path}")
        diagnostic = json.loads(path.read_text())
        if diagnostic["chains"] < 4 or diagnostic["draws_per_chain"] < 1000:
            raise ValueError(f"Refusing to report a pilot as a final fit: {name}")
        diagnostics.append(diagnostic)
    panel = load_panel("data/media.csv")
    seeds = np.random.SeedSequence(args.seed).spawn(len(MODELS) * 2)
    events, scores, forecasts, ppc_rows, prior_rows, saved_arrays = {}, {}, {}, [], [], {}
    for index, name in enumerate(MODELS):
        print(f"Evaluating final posterior: {name}", flush=True)
        idata = az.from_netcdf(results / name / "posterior.nc")
        if "level" not in idata.posterior:
            raise ValueError(f"Expected final-regime parameterization; do not evaluate an old alpha fit: {name}")
        if idata.posterior.sizes["chain"] != diagnostics[index]["chains"] or idata.posterior.sizes["draw"] != diagnostics[index]["draws_per_chain"]:
            raise ValueError(f"Posterior and diagnostics dimensions disagree: {name}")
        draws = extract_draws(idata)
        family, wide = name.split("_")[0], name.endswith("_wide")
        output = evaluate_posterior(panel, draws, family, name, np.random.default_rng(seeds[index * 2]),
                                    args.batch_size, args.repetitions, chains=diagnostics[index]["chains"], wide=wide)
        events[name], scores[name], forecasts[name], checks, arrays = output
        ppc_rows.extend(checks)
        prior, prior_arrays = prior_predictive_checks(panel, family, wide, name,
            np.random.default_rng(seeds[index * 2 + 1]), args.repetitions)
        prior_rows.append(prior)
        arrays.update(prior_arrays)
        saved_arrays.update({name + "__" + key: value for key, value in arrays.items()})
        idata.close()
        del draws, idata
    # Load truth only after computing predictions and baseline detections.
    baseline = baseline_detector(panel)
    truth = pd.read_csv("data/truth.csv", keep_default_na=False)
    truth["tau"] = pd.to_numeric(truth["tau"], errors="coerce")
    detection = {}
    for name in MODELS:
        detection[name], events[name] = detection_metrics(events[name], truth)
        events[name].to_csv(results / f"events_{name}.csv", index=False)
        scores[name].to_csv(results / f"forecast_scores_{name}.csv", index=False)
    baseline_metrics, baseline = detection_metrics(baseline, truth, baseline=True)
    baseline.to_csv(results / "events_baseline.csv", index=False)
    sensitivity_rows, sensitivity_summary = [], {}
    for family in ("normal", "student"):
        base = events[family].set_index("series")
        alternative = events[family + "_wide"].set_index("series").reindex(base.index)
        for series in base.index:
            sensitivity_rows.append({
                "family": family, "series": series,
                "p_material_default": float(base.loc[series, "p_material"]),
                "p_material_wide": float(alternative.loc[series, "p_material"]),
                "p_material_difference": float(alternative.loc[series, "p_material"] - base.loc[series, "p_material"]),
                "ratio_median_default": float(base.loc[series, "effective_ratio_median"]),
                "ratio_median_wide": float(alternative.loc[series, "effective_ratio_median"]),
                "alert_default": bool(base.loc[series, "alert"]),
                "alert_wide": bool(alternative.loc[series, "alert"]),
            })
        sensitivity_summary[family] = {
            "max_abs_p_material_difference": float((alternative.p_material - base.p_material).abs().max()),
            "mean_abs_p_material_difference": float((alternative.p_material - base.p_material).abs().mean()),
            "max_abs_ratio_median_difference": float((alternative.effective_ratio_median - base.effective_ratio_median).abs().max()),
            "alerts_added": alternative.index[alternative.alert & ~base.alert].tolist(),
            "alerts_removed": base.index[base.alert & ~alternative.alert].tolist(),
        }
    comparisons = {
        "student_minus_normal": compare_forecasts(scores["student"], scores["normal"]),
        "student_wide_minus_normal_wide": compare_forecasts(scores["student_wide"], scores["normal_wide"]),
        "normal_wide_minus_normal": compare_forecasts(scores["normal_wide"], scores["normal"]),
        "student_wide_minus_student": compare_forecasts(scores["student_wide"], scores["student"]),
    }
    for label, (first, second) in {
        "student_minus_normal": ("student", "normal"),
        "student_wide_minus_normal_wide": ("student_wide", "normal_wide"),
        "normal_wide_minus_normal": ("normal_wide", "normal"),
        "student_wide_minus_student": ("student_wide", "student"),
    }.items():
        comparisons[label]["difference_mcse"] = float(np.hypot(
            forecasts[first]["log_score_mcse"], forecasts[second]["log_score_mcse"]))
    pd.DataFrame(prior_rows).to_csv(results / "prior_checks.csv", index=False)
    pd.DataFrame(ppc_rows).to_csv(results / "ppc_checks.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(results / "sensitivity.csv", index=False)
    pd.DataFrame(diagnostics).drop(columns=["sample_stats_names"]).to_csv(results / "diagnostics.csv", index=False)
    np.savez_compressed(results / "predictive_arrays.npz", series=np.array(panel.series),
                        tau=panel.tau, **saved_arrays)
    summary = {
        "design": {"series": len(panel.series), "calibration_days": 28,
                   "training_days": panel.train_y.shape[1], "test_days": panel.test_y.shape[1],
                   "training_observations": int(panel.train_y.size), "test_observations": int(panel.test_y.size),
                   "candidate_onsets": [int(panel.tau.min()), int(panel.tau.max())],
                   "alert_eligible_onsets": [28, 112], "lower_material_ratio": LOWER_RATIO,
                   "upper_material_ratio": UPPER_RATIO, "directional_alert_probability": ALERT_PROBABILITY,
                   "posterior_predictive_repetitions": args.repetitions,
                   "evaluation_seed": args.seed,
                   "effect_interval": "90% equal-tail mixture interval including the exact null mass at ratio one",
                   "date_interval": "90% conditional on change, interior date, and the alerted material direction",
                   "score": "sum of marginal daily log predictive densities of log normalized spend; series-block paired SE",
                   "score_mcse": "approximate first-order delta-method ArviZ mean MCSE of summed density-ratio influences, retaining within-chain autocorrelation; independent-fit errors combined in quadrature; not a finite-MC log-bias correction or convergence certificate",
                   "coverage_scope": "descriptive coverage in this one simulated panel, not a general calibration claim"},
        "detection": detection, "baseline": baseline_metrics,
        "practical_probability_diagnostics": {
            name: {"max_mcse": float(events[name].p_material_mcse.max()),
                   "max_chain_mean_range": float(events[name].p_material_chain_mean_range.max()),
                   "max_mcse_series": str(events[name].loc[events[name].p_material_mcse.idxmax(), "series"]),
                   "max_chain_mean_range_series": str(events[name].loc[events[name].p_material_chain_mean_range.idxmax(), "series"]),
                   "max_alert_direction_mcse": float(events[name].p_alert_direction_mcse.max()),
                   "max_alert_direction_chain_mean_range": float(events[name].p_alert_direction_chain_mean_range.max()),
                   "series_within_two_mcse_of_alert_threshold": events[name].loc[
                       (events[name].p_alert_direction - ALERT_PROBABILITY).abs() <= 2 * events[name].p_alert_direction_mcse,
                       "series"].tolist()}
            for name in MODELS},
        "forecast": forecasts, "comparison": comparisons, "diagnostics": diagnostics,
        "sensitivity": sensitivity_summary, "prior_predictive": prior_rows,
        "posterior_predictive": ppc_rows,
    }
    (results / "summary.json").write_text(json.dumps(native(summary), indent=2, allow_nan=False) + "\n")
    headline = pd.DataFrame([
        {"model": name, "alerts": detection[name]["alerts"],
         "true_positives": detection[name]["true_positives"],
         "false_positives": detection[name]["false_positives"],
         "log_score": forecasts[name]["log_predictive_density_sum"],
         "log_rmse": forecasts[name]["log_rmse"],
         "coverage_90": forecasts[name]["predictive_90_coverage"]}
        for name in MODELS])
    print(headline.to_string(index=False, float_format=lambda value: f"{value:.4g}"), flush=True)
    print("Student-t minus Normal:", json.dumps(comparisons["student_minus_normal"]), flush=True)
    print("Full results written to results/summary.json and companion CSV files.", flush=True)


if __name__ == "__main__":
    main()
