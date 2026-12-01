"""Checks for benchmark truth, leakage boundaries, and reproducibility."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.simulate import MEDIA_COLUMNS, simulate, write_dataset


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config/simulation.json"


def config():
    return json.loads(CONFIG_PATH.read_text())


def test_complete_panel_and_split_boundaries():
    media, truth, _ = simulate(config())
    assert len(media) == 6240
    assert media.groupby("split").size().to_dict() == {"calibration": 840, "test": 1200, "train": 4200}
    assert media.day.min() == -28 and media.day.max() == 179
    assert not media.duplicated(["date", "market", "channel"]).any()
    assert media.groupby("series").size().eq(208).all()
    assert media.spend.gt(0).all()
    assert list(media.columns) == MEDIA_COLUMNS
    assert not {"tau", "ratio", "has_change", "group", "log_shock"}.intersection(media.columns)
    assert truth["group"].value_counts().to_dict() == {"null": 12, "moderate": 6, "small": 6, "large": 6}
    assert truth.loc[truth.has_change, "tau"].between(35, 104).all()
    assert truth.loc[~truth.has_change, "tau"].isna().all()
    for _, group in truth[truth.has_change].groupby("group"):
        assert group.ratio.gt(1).sum() == 3
        assert group.ratio.lt(1).sum() == 3


def test_reproducible_bytes_and_independent_truth(tmp_path):
    first = write_dataset(CONFIG_PATH, tmp_path / "first")
    second = write_dataset(CONFIG_PATH, tmp_path / "second")
    assert first["sha256"] == second["sha256"]
    current = config()
    _, truth, _ = simulate(current)
    altered = copy.deepcopy(current)
    altered["spikes"]["probability"] = 0.5
    for channel in altered["channels"]:
        channel["log_sigma"] *= 3
    _, altered_truth, _ = simulate(altered)
    pd.testing.assert_frame_equal(truth, altered_truth)


def test_noiseless_step_is_persistent_and_starts_at_truth():
    current = config()
    current["linear_trend_log_change"] = 0
    current["spikes"]["probability"] = 0
    for channel in current["channels"]:
        channel.update(log_sigma=0, weekly_sin=0, weekly_cos=0)
    media, truth, spikes = simulate(current)
    assert spikes.empty
    for event in truth.itertuples():
        series = media[media.series == event.series].set_index("day").spend
        base = series.loc[-1]
        if event.has_change:
            assert np.allclose(series[series.index < event.tau], base)
            assert np.allclose(series[series.index >= event.tau], base * event.ratio)
            assert series.loc[event.tau - 1] == base
            assert np.isclose(series.loc[event.tau] / base, event.ratio)
        else:
            assert np.allclose(series, base)


def test_shock_audit_exactly_reconstructs_spike_multiplier():
    current = config()
    with_spikes, truth, spikes = simulate(current)
    current["spikes"]["probability"] = 0
    without_spikes, same_truth, _ = simulate(current)
    pd.testing.assert_frame_equal(truth, same_truth)
    observed_log_ratio = np.log(with_spikes.spend.to_numpy() / without_spikes.spend.to_numpy())
    audit = with_spikes[["series", "day"]].merge(
        spikes[["series", "day", "log_shock"]], how="left", on=["series", "day"], validate="one_to_one")
    assert np.allclose(observed_log_ratio, audit.log_shock.fillna(0).to_numpy(), atol=1e-12)
