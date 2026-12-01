"""Generate the spend benchmark with separate event and shock records.

Run from the project root: python -m src.simulate
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEDIA_COLUMNS = ["date", "day", "market", "channel", "series", "spend", "split"]


def validate_config(config: dict) -> None:
    """Reject ambiguous time boundaries and inconsistent event assignments."""
    n_series = len(config["markets"]) * len(config["channels"])
    groups = config["steps"]["groups"]
    if sum(group["count"] for group in groups) != n_series:
        raise ValueError("Step-group counts must sum to the number of series.")
    if not np.isclose(sum(ch["share"] for ch in config["channels"]), 1):
        raise ValueError("Channel budget shares must sum to one.")
    if not 0 < config["training_days"] < config["analysis_days"]:
        raise ValueError("Training must be a nonempty proper prefix of analysis.")
    lower, upper = (config["steps"][key] for key in ("onset_min_day", "onset_max_day"))
    if not 0 <= lower <= upper < config["training_days"]:
        raise ValueError("Every change must start within the training period.")
    for group in groups:
        if group["upward_ratio"] < 1:
            raise ValueError("Use an upward ratio >= 1; reciprocal decreases are automatic.")
        if group["upward_ratio"] > 1 and group["count"] % 2:
            raise ValueError("Non-null groups need an even count to balance directions.")
    if not 0 <= config["spikes"]["probability"] <= 1:
        raise ValueError("Spike probability must lie in [0, 1].")
    if any(ch["log_sigma"] < 0 or ch["share"] <= 0 for ch in config["channels"]):
        raise ValueError("Channel shares must be positive and noise scales nonnegative.")


def simulate(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return observations, event truth, and injected shocks.

    Separate random streams keep assignments and dates independent of noise.
    """
    validate_config(config)
    assignment_seed, onset_seed, noise_seed = np.random.SeedSequence(config["seed"]).spawn(3)
    assignment_rng = np.random.default_rng(assignment_seed)
    onset_rng = np.random.default_rng(onset_seed)
    gaussian_seed, indicator_seed, amplitude_seed = noise_seed.spawn(3)
    gaussian_rng = np.random.default_rng(gaussian_seed)
    indicator_rng = np.random.default_rng(indicator_seed)
    amplitude_rng = np.random.default_rng(amplitude_seed)

    series_definitions = [(market, size, channel)
                          for market, size in config["markets"].items()
                          for channel in config["channels"]]
    days = np.arange(-config["calibration_days"], config["analysis_days"])
    dates = pd.Timestamp(config["analysis_start_date"]) + pd.to_timedelta(days, unit="D")
    split = np.where(days < 0, "calibration",
                     np.where(days < config["training_days"], "train", "test"))

    assignments = []
    for group in config["steps"]["groups"]:
        upward = group["upward_ratio"]
        ratios = ([1.0] * group["count"] if upward == 1 else
                  [upward] * (group["count"] // 2) + [1 / upward] * (group["count"] // 2))
        assignments.extend((group["name"], ratio) for ratio in ratios)
    assignments = [assignments[i] for i in assignment_rng.permutation(len(assignments))]
    # Draw a possible onset for each series; null-series draws are unused.
    onsets = onset_rng.integers(config["steps"]["onset_min_day"],
                               config["steps"]["onset_max_day"] + 1,
                               size=len(series_definitions))
    shape = (len(series_definitions), len(days))
    gaussian = gaussian_rng.normal(size=shape)
    has_spike = indicator_rng.random(shape) < config["spikes"]["probability"]
    spike_amplitude = amplitude_rng.normal(0, config["spikes"]["log_scale"], size=shape)
    log_spikes = np.where(has_spike, spike_amplitude, 0)

    media_parts, truth_rows, spike_parts = [], [], []
    phase = 2 * np.pi * days / 7
    trend = config["linear_trend_log_change"] * days / (config["analysis_days"] - 1)
    for i, ((market, size, channel), (group, ratio)) in enumerate(zip(series_definitions, assignments)):
        series = market + "_" + channel["name"].replace(" ", "_")
        has_change = ratio != 1
        tau = int(onsets[i]) if has_change else None
        base = config["daily_total_reference_spend"] * size * channel["share"]
        weekly = channel["weekly_sin"] * np.sin(phase) + channel["weekly_cos"] * np.cos(phase)
        step = np.where(days >= tau, np.log(ratio), 0) if has_change else np.zeros(len(days))
        log_relative_spend = weekly + trend + step + channel["log_sigma"] * gaussian[i] + log_spikes[i]
        spend = base * np.exp(log_relative_spend)
        media_parts.append(pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"), "day": days,
            "market": market, "channel": channel["name"], "series": series,
            "spend": spend, "split": split,
        }))
        truth_rows.append({"series": series, "market": market, "channel": channel["name"],
                           "has_change": has_change, "tau": tau, "ratio": ratio, "group": group})
        active = has_spike[i]
        spike_parts.append(pd.DataFrame({
            "series": series, "date": dates[active].strftime("%Y-%m-%d"),
            "day": days[active], "split": split[active],
            "log_shock": log_spikes[i, active], "multiplier": np.exp(log_spikes[i, active]),
        }))
    media = pd.concat(media_parts, ignore_index=True)[MEDIA_COLUMNS]
    truth = pd.DataFrame(truth_rows).astype({"tau": "Int64"})
    spikes = pd.concat(spike_parts, ignore_index=True)
    assert not media.duplicated(["series", "day"]).any()
    assert media["spend"].gt(0).all() and np.isfinite(media["spend"]).all()
    assert media.groupby("series").size().eq(len(days)).all()
    assert truth.loc[truth.has_change, "tau"].lt(config["training_days"]).all()
    return media, truth, spikes


def write_dataset(config_path: Path, output_dir: Path) -> dict:
    """Write the CSVs and a manifest with settings and file hashes."""
    config = json.loads(config_path.read_text())
    media, truth, spikes = simulate(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {"media.csv": media, "truth.csv": truth, "injected_spikes.csv": spikes}
    for name, frame in frames.items():
        frame.to_csv(output_dir / name, index=False, float_format="%.12g", lineterminator="\n")
    manifest = {
        "seed": config["seed"],
        "generator": "src/simulate.py; independent spend-only simulation",
        "simmmulator_executed": False,
        "row_counts": {name: len(frame) for name, frame in frames.items()},
        "split_counts": {str(k): int(v) for k, v in media["split"].value_counts().sort_index().items()},
        "group_counts": {str(k): int(v) for k, v in truth["group"].value_counts().sort_index().items()},
        "date_min": str(media.date.min()), "date_max": str(media.date.max()),
        "sha256": {name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
                   for name in frames},
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "spikes_by_split": {str(k): int(v) for k, v in spikes["split"].value_counts().sort_index().items()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/simulation.json")
    parser.add_argument("--outdir", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()
    print(json.dumps(write_dataset(args.config, args.outdir), indent=2))


if __name__ == "__main__":
    main()
