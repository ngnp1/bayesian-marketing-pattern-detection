"""Independent mathematical and leakage checks for the change-point models.

The reference likelihood below uses explicit state/time loops and analytic
density formulas. It does not reuse the model's cumulative-sum or SciPy-density
implementation, so it can detect errors in state boundaries and marginalization.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import betaln, logit

from src.models import (
    Panel,
    build_model,
    component_loglik,
    design_matrix,
    load_panel,
    prior_settings,
    state_weights,
)
from src.evaluate import compare_forecasts, evaluate_posterior, log_score_influence, weighted_quantiles


DATA_PATH = Path(__file__).resolve().parents[1] / "data/media.csv"


def _density_log(y, mu, sigma, family):
    residual = (np.asarray(y) - np.asarray(mu)) / sigma
    if family == "normal":
        return -0.5 * math.log(2 * math.pi) - np.log(sigma) - 0.5 * residual**2
    if family == "student":
        return (
            math.lgamma(2.5)
            - math.lgamma(2)
            - 0.5 * math.log(4 * math.pi)
            - np.log(sigma)
            - 2.5 * np.log1p(residual**2 / 4)
        )
    raise ValueError(family)


def _small_panel():
    rng = np.random.default_rng(1947)
    n_train, n_series = 8, 3
    return Panel(
        series=["A_search", "B_social", "C_search"],
        channels=["social", "search"],
        channel_idx=np.array([1, 0, 1]),
        markets=["A", "B", "C"],
        scale=np.array([100.0, 300.0, 600.0]),
        train_y=rng.normal(0.1, 0.2, size=(n_series, n_train)),
        test_y=rng.normal(0.1, 0.2, size=(n_series, 3)),
        train_x=design_matrix(np.arange(n_train), n_train),
        test_x=design_matrix(np.arange(n_train, n_train + 3), n_train),
        train_dates=np.arange(n_train),
        test_dates=np.arange(n_train, n_train + 3),
        tau=np.arange(1, n_train),
    )


def _draws():
    return {
        "level": np.array([[0.1, -0.1, 0.2], [-0.1, 0.2, 0.0]]),
        "delta": np.array([[0.0, 0.35, -0.25], [0.3, -0.2, 0.1]]),
        "beta": np.array(
            [[[0.12, -0.07, 0.08], [-0.03, 0.04, -0.05]],
             [[-0.06, 0.02, -0.03], [0.08, -0.02, 0.04]]]
        ),
        "sigma": np.array([[0.25, 0.30], [0.35, 0.20]]),
        "p": np.array([0.2, 0.7]),
    }


def _brute_states(panel, draws, sample, family):
    """Compute each full-sequence likelihood independently, including null."""
    result = np.empty((len(panel.series), len(panel.tau) + 1))
    for g, channel in enumerate(panel.channel_idx):
        mu = draws["level"][sample, g] + panel.train_x @ draws["beta"][sample, channel]
        sigma = draws["sigma"][sample, channel]
        for state, tau in enumerate([None, *panel.tau]):
            total = 0.0
            for day in range(panel.train_y.shape[1]):
                location = mu[day]
                if tau is not None and day < tau:
                    location -= draws["delta"][sample, g]
                total += float(_density_log(panel.train_y[g, day], location, sigma, family))
            result[g, state] = total
    return result


def _original_state_masses(panel, draws, sample, family, wide=False):
    """Original prior times likelihood after each state's unit-Jacobian map.

    The original model has alpha ~ Normal(0,a), independent of delta and z.
    For fixed final level, alpha=level in the null state and alpha=level-delta
    in a changed state. Its prior therefore belongs INSIDE the state sum.
    This reference does not use the implementation's density-ratio correction.
    """
    likelihood = np.exp(_brute_states(panel, draws, sample, family))
    p = draws["p"][sample]
    state_prior = np.array([1 - p, *([p / len(panel.tau)] * len(panel.tau))])
    intercept_prior = np.empty_like(likelihood)
    for group in range(len(panel.series)):
        for state in range(len(panel.tau) + 1):
            original_alpha = draws["level"][sample, group]
            if state:
                original_alpha -= draws["delta"][sample, group]
            intercept_prior[group, state] = math.exp(float(_density_log(
                original_alpha, 0, prior_settings(wide)["alpha"], "normal")))
    return likelihood * state_prior * intercept_prior


@pytest.mark.parametrize("family", ["normal", "student"])
def test_cumulative_likelihood_matches_explicit_state_time_sum(family):
    panel, draws = _small_panel(), _draws()
    # Include both endpoints to catch prefix/suffix off-by-one errors even
    # though actual model support contains only internal boundaries.
    panel.tau = np.arange(panel.train_y.shape[1] + 1)
    mu = np.stack([
        draws["level"][s, :, None]
        + np.stack([panel.train_x @ draws["beta"][s, c] for c in panel.channel_idx])
        for s in range(len(draws["p"]))
    ])
    null, changed = component_loglik(
        panel.train_y, mu, draws["delta"], draws["sigma"][:, panel.channel_idx], panel.tau, family
    )
    for sample in range(len(draws["p"])):
        # This low-level helper keeps its original convention: mu is the
        # pre-change location. The production final-level builder supplies
        # level-delta to it. Check the helper's own documented boundary sum.
        expected = np.empty((len(panel.series), len(panel.tau) + 1))
        for group, channel in enumerate(panel.channel_idx):
            for state, onset in enumerate([None, *panel.tau]):
                locations = mu[sample, group].copy()
                if onset is not None:
                    locations[np.arange(len(locations)) >= onset] += draws["delta"][sample, group]
                expected[group, state] = _density_log(
                    panel.train_y[group], locations, draws["sigma"][sample, channel], family
                ).sum()
        np.testing.assert_allclose(null[sample], expected[:, 0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(changed[sample], expected[:, 1:], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("family", ["normal", "student"])
@pytest.mark.parametrize("wide", [False, True])
def test_state_weights_are_bayes_normalized_within_each_draw_and_series(family, wide):
    panel, draws = _small_panel(), _draws()
    weights = state_weights(panel, draws, family, wide=wide)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, atol=1e-12)
    assert np.all(weights >= 0)
    for sample in range(len(draws["p"])):
        numerator = _original_state_masses(panel, draws, sample, family, wide)
        expected = numerator / numerator.sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(weights[sample], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("family", ["normal", "student"])
@pytest.mark.parametrize("wide", [False, True])
def test_zero_effect_recovers_state_prior_exactly(family, wide):
    panel, draws = _small_panel(), _draws()
    draws["delta"][:] = 0
    weights = state_weights(panel, draws, family, wide=wide)
    for sample, p in enumerate(draws["p"]):
        np.testing.assert_allclose(weights[sample, :, 0], 1 - p, atol=1e-12)
        np.testing.assert_allclose(weights[sample, :, 1:], p / len(panel.tau), atol=1e-12)


@pytest.mark.parametrize("family", ["normal", "student"])
@pytest.mark.parametrize("wide", [False, True])
def test_compiled_pymc_joint_equals_independent_likelihood_and_proper_priors(family, wide):
    panel, draws = _small_panel(), _draws()
    settings = prior_settings(wide)
    sample, p = 1, draws["p"][1]
    # Sum the original alpha prior separately inside each discrete state.
    # The resulting joint density is on (level,delta), not (alpha,delta).
    expected_marginal = np.log(_original_state_masses(panel, draws, sample, family, wide).sum(axis=1)).sum()
    expected_prior = 0.0
    for name in ["delta", "beta"]:
        expected_prior += _density_log(draws[name][sample], 0, settings[name], "normal").sum()
    expected_prior += (
        math.log(2) + _density_log(draws["sigma"][sample], 0, settings["sigma"], "normal")
    ).sum()
    expected_prior += (
        (settings["p_a"] - 1) * math.log(p)
        + (settings["p_b"] - 1) * math.log1p(-p)
        - betaln(settings["p_a"], settings["p_b"])
    )

    model = build_model(panel, family, wide)
    point = model.initial_point()
    for name in ["level", "delta", "beta"]:
        point[name] = draws[name][sample]
    point["sigma_log__"] = np.log(draws["sigma"][sample])
    point["p_logodds__"] = np.asarray(logit(p))
    # Disable transformation Jacobians to compare densities on the original
    # sigma,p scales against the independently calculated proper priors.
    actual_joint = model.compile_logp(jacobian=False)(point)
    # PyTensor stores exactly representable scalar constants as float32 and
    # can evaluate their log/gamma normalizers at that precision. Component
    # inspection gives differences below 2e-8 for this fixture; allow 1e-7
    # absolute error while the independent NumPy likelihood tests use 1e-12.
    np.testing.assert_allclose(actual_joint, expected_marginal + expected_prior, rtol=0, atol=1e-7)


def test_forecast_changes_cannot_change_calibration_or_training(tmp_path):
    frame = pd.read_csv(DATA_PATH)
    panel = load_panel(DATA_PATH)
    frame.loc[frame.split == "test", "spend"] *= 100
    altered = tmp_path / "altered.csv"
    frame.to_csv(altered, index=False)
    other = load_panel(altered)
    np.testing.assert_array_equal(panel.scale, other.scale)
    np.testing.assert_array_equal(panel.train_y, other.train_y)
    np.testing.assert_array_equal(panel.train_x, other.train_x)
    np.testing.assert_array_equal(panel.test_x, other.test_x)
    np.testing.assert_array_equal(panel.tau, np.arange(1, panel.train_y.shape[1]))


def test_calibration_requirement_applies_to_every_series(tmp_path):
    frame = pd.read_csv(DATA_PATH)
    names = sorted(frame.series.unique())
    removed = frame.index[(frame.series == names[0]) & (frame.day == -28)][0]
    extra = frame[(frame.series == names[1]) & (frame.day == -28)].copy()
    extra["day"] = -29
    extra["date"] = (pd.to_datetime(extra.date) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    frame = pd.concat([frame.drop(index=removed), extra], ignore_index=True)
    path = tmp_path / "unbalanced.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="[Cc]alibration"):
        load_panel(path)


def test_calibration_cannot_include_a_future_observation(tmp_path):
    frame = pd.read_csv(DATA_PATH)
    moved = frame.index[frame.split == "calibration"][0]
    frame.loc[moved, "day"] = 180
    frame.loc[moved, "date"] = "2026-12-31"
    path = tmp_path / "leaked.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="[Cc]alibration"):
        load_panel(path)


@pytest.mark.parametrize("family", ["normal", "student"])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("batch_size,chains,indices", [
    (1, 1, [0, 1, 1]), (2, 1, [0, 1, 1]), (4, 1, [0, 1, 1]),
    (3, 2, [0, 0, 1, 1]),
])
def test_forecast_mixes_training_conditioned_states_then_draws(family, wide, batch_size, chains, indices):
    panel, initial = _small_panel(), _draws()
    # Three draws exercise an incomplete final batch as well as a single batch.
    draws = {name: values[indices] for name, values in initial.items()}
    draws_per_chain = len(draws["p"]) // chains
    total_density = np.zeros_like(panel.test_y)
    chain_density = np.zeros((chains,) + panel.test_y.shape)
    total_log_location = np.zeros_like(panel.test_y)
    expected_change_probability = np.zeros(len(panel.series))
    for sample in range(len(draws["p"])):
        unnormalized = _original_state_masses(panel, draws, sample, family, wide)
        probabilities = unnormalized / unnormalized.sum(axis=1, keepdims=True)
        expected_change_probability += probabilities[:, 1:].sum(axis=1) / len(draws["p"])
        for group, channel in enumerate(panel.channel_idx):
            for day in range(panel.test_y.shape[1]):
                base = draws["level"][sample, group] + panel.test_x[day] @ draws["beta"][sample, channel]
                for state in range(len(panel.tau) + 1):
                    # Every allowed change precedes the forecast horizon;
                    # the transformed final level is common to all states.
                    location = base
                    density = math.exp(float(_density_log(
                        panel.test_y[group, day], location, draws["sigma"][sample, channel], family)))
                    total_density[group, day] += probabilities[group, state] * density
                    chain_density[sample // draws_per_chain, group, day] += probabilities[group, state] * density
                    total_log_location[group, day] += probabilities[group, state] * location
    expected_log_density = np.log(total_density / len(draws["p"]))
    expected_log_mean = total_log_location / len(draws["p"])
    events, scores, forecast, _, arrays = evaluate_posterior(
        panel, draws, family, "test", np.random.default_rng(349),
        batch_size=batch_size, repetitions=3, chains=chains, wide=wide
    )
    np.testing.assert_allclose(events.p_change, expected_change_probability, atol=1e-12)
    np.testing.assert_allclose(arrays["test_log_predictive_density"], expected_log_density, atol=1e-12)
    np.testing.assert_allclose(arrays["test_predicted_log_mean"], expected_log_mean, atol=1e-12)
    np.testing.assert_allclose(scores.log_predictive_density_sum, expected_log_density.sum(axis=1), atol=1e-12)
    np.testing.assert_allclose(forecast["log_predictive_density_sum"], expected_log_density.sum(), atol=1e-12)
    expected_chain_scores = np.log(chain_density / draws_per_chain).sum(axis=(1, 2))
    np.testing.assert_allclose(forecast["chain_log_predictive_density_sum"], expected_chain_scores, atol=1e-12)
    np.testing.assert_allclose(forecast["chain_log_score_range"], np.ptp(expected_chain_scores), atol=1e-12)
    expected_rmse = np.sqrt(np.mean((panel.test_y - expected_log_mean) ** 2))
    np.testing.assert_allclose(forecast["log_rmse"], expected_rmse, atol=1e-12)


def test_effect_quantiles_preserve_the_exact_null_atom():
    # A 20% negative, 60% null, and 20% positive mixture must have median zero;
    # interpolation between ordered support points would be incorrect here.
    values = np.array([0.5, 0.0, -0.4, 999.0])
    weights = np.array([2.0, 6.0, 2.0, 0.0])
    np.testing.assert_array_equal(weighted_quantiles(values, weights), [-0.4, 0.0, 0.5])
    np.testing.assert_array_equal(weighted_quantiles(values, weights, [0.21, 0.5, 0.79]), [0.0, 0.0, 0.0])
    assert np.isnan(weighted_quantiles(values, np.zeros_like(weights))).all()


def test_paired_forecast_comparison_aligns_series_before_computing_uncertainty():
    a = pd.DataFrame({
        "series": ["A", "B", "C"],
        "log_predictive_density_sum": [5.0, 7.0, 10.0],
        "test_days": [2, 2, 2],
    })
    b = pd.DataFrame({
        "series": ["C", "A", "B"],
        "log_predictive_density_sum": [5.0, 3.0, 8.0],
        "test_days": [2, 2, 2],
    })
    result = compare_forecasts(a, b)
    # Correctly aligned paired differences are [2, -1, 5], with sample variance9.
    np.testing.assert_allclose(result["difference_total"], 6.0)
    np.testing.assert_allclose(result["standard_error_series_blocks"], math.sqrt(27))
    np.testing.assert_allclose(result["difference_per_observation"], 1.0)
    assert result["series_with_positive_difference"] == 2


def test_log_score_influence_matches_finite_posterior_weight_perturbation():
    # Change posterior mixture weights while holding all component densities
    # fixed. A finite difference of the actual log mixture score independently
    # checks the influence derivative used for Monte Carlo error estimation.
    density = np.array([
        [0.2, 1.4, 0.8], [1.7, 0.3, 0.5], [0.6, 0.9, 2.1],
        [1.2, 0.7, 0.4], [0.9, 1.1, 0.2],
    ])
    weights = np.full(len(density), 1 / len(density))
    direction = np.array([0.4, -0.3, 0.2, -0.1, -0.2])
    epsilon = 1e-6
    def score(mixture_weights):
        return np.log(mixture_weights @ density).sum()
    finite_derivative = (score(weights + epsilon * direction)
                         - score(weights - epsilon * direction)) / (2 * epsilon)
    influence = log_score_influence(np.log(density), np.log(weights @ density))
    np.testing.assert_allclose(influence.mean(), 0, atol=1e-14)
    np.testing.assert_allclose(direction @ influence, finite_derivative, rtol=1e-8, atol=1e-10)
