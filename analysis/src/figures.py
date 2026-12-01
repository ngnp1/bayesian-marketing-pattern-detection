"""Draw the report figures from saved results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter, PercentFormatter
import numpy as np
import pandas as pd

from .models import load_panel


NAVY, TEAL, ORANGE, GRAY = "#17324d", "#007f86", "#b86f28", "#6d7986"
MODEL_COLORS = {"normal": NAVY, "student": TEAL, "normal_wide": "#7690ab", "student_wide": "#70afa8"}
MODEL_LABELS = {"normal": "Gaussian", "student": "Student-t", "normal_wide": "Gaussian, wider priors", "student_wide": "Student-t, wider priors"}
GROUP_COLORS = {"null": GRAY, "small": "#997bb5", "moderate": TEAL, "large": ORANGE}
OUTPUT = Path("figures")


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Latin Modern Roman", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "normal", "axes.labelsize": 9,
        "axes.edgecolor": "#aeb8c2", "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": NAVY, "text.color": NAVY,
        "xtick.color": GRAY, "ytick.color": GRAY,
        "grid.color": "#e6eaee", "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name):
    OUTPUT.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def read_events(name):
    frame = pd.read_csv(f"results/events_{name}.csv")
    frame["group"] = frame["group"].fillna("null")
    return frame


def data_examples(panel, truth):
    """Use the first series in each group, sorted by name."""
    examples = [truth[truth.group == group].sort_values("series").iloc[0]
                for group in ("null", "small", "moderate", "large")]
    dates = pd.to_datetime(np.r_[panel.train_dates, panel.test_dates])
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True, sharey=True)
    values = [np.exp(np.r_[panel.train_y[panel.series.index(e.series)],
                           panel.test_y[panel.series.index(e.series)]]) for e in examples]
    low, high = min(v.min() for v in values), max(v.max() for v in values)
    for ax, event in zip(axes.flat, examples):
        index = panel.series.index(event.series)
        relative_spend = np.exp(np.r_[panel.train_y[index], panel.test_y[index]])
        ax.axvspan(dates[140] - pd.Timedelta(hours=12), dates[-1], color="#edf3f6", zorder=0)
        ax.scatter(dates, relative_spend, s=7, color=NAVY, alpha=0.66, linewidths=0)
        ax.axhline(1, color="#a8b1bb", lw=0.7)
        if event.has_change:
            ax.axvline(dates[int(event.tau)], color=ORANGE, lw=1.1, ls="--")
        ratio_text = f"{event.ratio:.2f}" if event.has_change else "1.00"
        change = "No change" if event.group == "null" else f"{event.group.capitalize()} change"
        ax.set_title(f"{event.market} / {event.channel}\n{change}, true ratio {ratio_text}", loc="left")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([0.25, 0.5, 1, 2, 4])
        ax.set_ylim(low / 1.15, high * 1.15)
        ax.grid(axis="y", which="major")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for ax in axes[:, 0]:
        ax.set_ylabel("Spend / calibration median\n(log scale)")
    fig.legend(handles=[Line2D([0], [0], marker="o", ls="", color=NAVY, label="Observed spend", markersize=4),
                        Line2D([0], [0], color=ORANGE, ls="--", label="True first changed day"),
                        Line2D([0], [0], color="#dce7ec", lw=7, label="Future evaluation")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.6)
    save(fig, "data_examples")


def prior_predictive(arrays):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
    for ax, suffix, title in zip(axes, ("", "_wide"), ("Main priors", "Wider priors")):
        for family in ("normal", "student"):
            name = family + suffix
            quantiles = np.exp(arrays[name + "__prior_pointwise_log_quantiles_median_series"])
            color = MODEL_COLORS[family]
            days = np.arange(quantiles.shape[1])
            ax.fill_between(days, quantiles[0], quantiles[-1], color=color, alpha=0.10)
            ax.plot(days, quantiles[0], color=color, lw=0.8, ls=":")
            ax.plot(days, quantiles[-1], color=color, lw=0.8, ls=":")
            ax.plot(days, quantiles[1], color=color, lw=1.25)
            ax.plot(days, quantiles[-2], color=color, lw=1.25)
        ax.axhline(1, color=GRAY, lw=0.75)
        for bound in (0.1, 10):
            ax.axhline(bound, color=GRAY, lw=0.6, ls="--", alpha=0.6)
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Analysis day")
        ax.set_xlim(0, 139)
        ax.grid(axis="y", which="major")
    axes[0].set_ylabel("Spend / calibration median\n(log scale)")
    fig.legend(handles=[Line2D([0], [0], color=NAVY, lw=1.5, label="Gaussian 90% bounds"),
                        Line2D([0], [0], color=NAVY, lw=0.8, ls=":", label="Gaussian 99% bounds"),
                        Line2D([0], [0], color=TEAL, lw=1.5, label="Student-t 90% bounds"),
                        Line2D([0], [0], color=TEAL, lw=0.8, ls=":", label="Student-t 99% bounds")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "prior_predictive")


def posterior_predictive(checks):
    specifications = [
        ("central_90_width", "Central 90% residual width", "Log-spend units"),
        ("fraction_abs_residual_gt_0.5", "Residuals beyond 0.5 log units", "Share of residuals"),
        ("maximum_abs_residual", "Largest absolute residual", "Log-spend units"),
        ("mean_lag1_residual_correlation", "Lag-one residual dependence", "Mean correlation"),
    ]
    order = ["normal", "student", "normal_wide", "student_wide"]
    labels = ["Gaussian", "Student-t", "Gaussian, wider", "Student-t, wider"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3))
    for ax, (statistic, title, xlabel) in zip(axes.flat, specifications):
        table = checks[checks.statistic == statistic].set_index("model").loc[order]
        for y, (name, row) in enumerate(table.iterrows()):
            ax.plot([row.replicated_q05, row.replicated_q95], [y - 0.10] * 2,
                    color=MODEL_COLORS[name], lw=3, alpha=0.8)
            ax.scatter(row.replicated_median, y - 0.10, color=MODEL_COLORS[name], s=24, zorder=3)
            ax.plot([row.observed_q05, row.observed_q95], [y + 0.13] * 2,
                    color="#232931", lw=1.1)
            ax.scatter(row.observed_median, y + 0.13, color="#232931", marker="x", s=29, zorder=4)
        ax.set_yticks(range(4), labels)
        ax.set_ylim(3.6, -0.6)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.6)
        if statistic == "fraction_abs_residual_gt_0.5":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        if statistic == "mean_lag1_residual_correlation":
            ax.axvline(0, color=GRAY, lw=0.7, ls="--")
    fig.legend(handles=[Line2D([0], [0], color=TEAL, marker="o", lw=3, markersize=4,
                               label="Replicated statistic and 90% predictive range"),
                        Line2D([0], [0], color="#232931", marker="x", lw=1.1,
                               label="Observed statistic and 90% posterior range")],
               ncol=1, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=1.8, w_pad=1.6)
    save(fig, "posterior_predictive")


def effect_intervals(events):
    base = events["normal"].copy()
    base["group_order"] = base.group.map({"null": 0, "small": 1, "moderate": 2, "large": 3})
    base = base.sort_values(["group_order", "series"])
    names = base.series.tolist()
    fig, ax = plt.subplots(figsize=(7.0, 8.8))
    ax.axvspan(0.8, 1.2, color="#f0f3f5", zorder=0)
    ax.axvline(1, color=GRAY, lw=0.7)
    for model, offset in (("normal", 0.13), ("student", -0.13)):
        table = events[model].set_index("series").loc[names]
        middle = table.effective_ratio_median.to_numpy()
        error = np.vstack([middle - table.effective_ratio_q05, table.effective_ratio_q95 - middle])
        ax.errorbar(middle, np.arange(len(names)) + offset, xerr=np.maximum(error, 0), fmt="o",
                    color=MODEL_COLORS[model], markersize=3.5, capsize=2, lw=1.1,
                    label=f"{MODEL_LABELS[model]} median and 90% interval")
    ax.scatter(base.ratio, np.arange(len(names)), marker="x", s=24, color="#24272a", label="Generating ratio", zorder=5)
    labels = [f"{row.market}  {row.channel}" for row in base.itertuples()]
    ax.set_yticks(np.arange(len(names)), labels, fontsize=8)
    for boundary in (11.5, 17.5, 23.5):
        ax.axhline(boundary, color="#d2dbe2", lw=0.7)
    for group, midpoint in (("Null", 5.5), ("Small", 14.5), ("Moderate", 20.5), ("Large", 26.5)):
        ax.text(1.015, midpoint, group, transform=ax.get_yaxis_transform(), rotation=90,
                va="center", ha="left", fontsize=8, color=GRAY)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.8, 1, 1.2, 1.5, 2, 3])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    minimum = min(events[name].effective_ratio_q05.min() for name in ("normal", "student"))
    maximum = max(events[name].effective_ratio_q95.max() for name in ("normal", "student"))
    ax.set_xlim(min(0.45, minimum * 0.92), max(2.2, maximum * 1.08))
    ax.set_ylim(len(names) - 0.4, -0.7)
    ax.grid(axis="x", which="major")
    ax.set_xlabel("Median spending ratio (log scale)")
    ax.set_title("Posterior spending ratios across all 30 series", loc="left", pad=13)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.58, 0.005), ncol=1)
    fig.tight_layout(rect=(0, 0.08, 0.97, 1))
    save(fig, "effect_intervals")


def future_comparison(summary, events):
    normal = pd.read_csv("results/forecast_scores_normal.csv").set_index("series")
    student = pd.read_csv("results/forecast_scores_student.csv").set_index("series").reindex(normal.index)
    group = events["normal"].set_index("series").group.reindex(normal.index)
    difference = student.log_predictive_density_per_day - normal.log_predictive_density_per_day
    detail = (-0.12, 0.18)
    inside = difference.between(*detail)
    groups = ("null", "small", "moderate", "large")
    positions = pd.Series(index=difference.index, dtype=float)
    for row, name in enumerate(groups):
        names = sorted(group[group == name].index)
        positions.loc[names] = row + np.linspace(-0.23, 0.23, len(names))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    for ax, mask in zip(axes, (pd.Series(True, index=difference.index), inside)):
        ax.axvline(0, color=GRAY, lw=0.85, ls="--")
        for name in groups:
            selected = mask & (group == name)
            ax.scatter(difference[selected], positions[selected], s=25,
                       color=GROUP_COLORS[name], edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_yticks(range(4), ["No change", "Small", "Moderate", "Large"])
        ax.set_ylim(3.5, -0.6)
        ax.set_xlabel("Student-t minus Gaussian\nlog score per future day")
        ax.grid(axis="x", alpha=0.6)
    axes[0].set_title("All 30 series", loc="left")
    axes[0].set_xlim(min(-0.18, difference.min() - 0.08), difference.max() + 0.12)
    axes[1].set_title(f"Central detail includes {inside.sum()} of 30", loc="left")
    axes[1].set_xlim(*detail)
    axes[1].set_xticks([-0.1, 0, 0.1])
    offsets = [(-7, -20), (-7, -19), (6, 14), (6, -12), (7, -22)]
    for series, offset in zip(difference.nlargest(5).index, offsets):
        axes[0].annotate(series.replace("_", " "),
                         xy=(difference[series], positions[series]), xytext=offset,
                         textcoords="offset points", fontsize=8.5,
                         ha="right" if offset[0] < 0 else "left",
                         arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.6})
    comparison = summary["comparison"]["student_minus_normal"]
    fig.text(0.5, 0.005,
             f"Total gain {comparison['difference_total']:.1f} with series-level SE {comparison['standard_error_series_blocks']:.1f}",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.065, 1, 1), w_pad=1.8)
    save(fig, "future_comparison")


def prior_sensitivity(events):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.1), gridspec_kw={"width_ratios": [1, 1.1]})
    cases = []
    low, high = -0.5, 1.5
    for row, family in enumerate(("normal", "student")):
        main = events[family].set_index("series").sort_index()
        wide = events[family + "_wide"].set_index("series").reindex(main.index)
        q0 = main[["p_up", "p_down"]].max(axis=1)
        q1 = wide[["p_up", "p_down"]].max(axis=1)
        change = 100 * (q1 - q0)
        low = min(low, change.min() - 0.1)
        high = max(high, change.max() + 0.1)
        offsets = np.linspace(-0.36, 0.36, len(main))
        axes[0].scatter(change, row + offsets, color=MODEL_COLORS[family], s=13,
                        edgecolors="white", linewidths=0.25, zorder=3)
        largest = change.abs().idxmax()
        position = row + offsets[main.index.get_loc(largest)]
        axes[0].annotate("AT Discovery" if largest == "AT_Google_Discovery" else largest.replace("_", " "),
                        xy=(change[largest], position), xytext=(-3, 16), textcoords="offset points",
                        ha="right", fontsize=8.5,
                        arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.6})
        near = ((q0 - 0.95).abs() < 0.04) | ((q1 - 0.95).abs() < 0.04)
        for series in main.index[near]:
            cases.append((family, series, q0[series], q1[series],
                          main.loc[series, "p_alert_direction_mcse"],
                          wide.loc[series, "p_alert_direction_mcse"]))
    axes[0].axvline(0, color=GRAY, lw=0.8, ls="--")
    axes[0].set_yticks([0, 1], ["Gaussian", "Student-t"])
    axes[0].set_ylim(1.6, -0.6)
    axes[0].set_xlim(low, high)
    axes[0].set_xlabel("Wider minus main priors\nChange in q in percentage points")
    axes[0].set_title("All 30 series per model", loc="left")
    axes[0].grid(axis="x", alpha=0.6)
    labels = []
    for row, (family, series, q0, q1, se0, se1) in enumerate(cases):
        color = MODEL_COLORS[family]
        axes[1].plot([q0, q1], [row - 0.12, row + 0.12], color=color, lw=0.7, alpha=0.6)
        axes[1].errorbar(q0, row - 0.12, xerr=2 * se0, fmt="o", markersize=4.3,
                         mfc="white", mec=color, ecolor=color, lw=0.9, capsize=2)
        axes[1].errorbar(q1, row + 0.12, xerr=2 * se1, fmt="D", markersize=3.7,
                         color=color, lw=0.9, capsize=2)
        short = series.replace("Google_", "").replace("_", " ")
        labels.append(MODEL_LABELS[family] + "\n" + short)
    axes[1].axvline(0.95, color=GRAY, lw=0.9, ls="--")
    axes[1].set_yticks(range(len(cases)), labels, fontsize=8.5)
    axes[1].set_ylim(len(cases) - 0.5, -0.5)
    axes[1].set_xlim(0.92, 1.00)
    axes[1].set_xticks([0.92, 0.94, 0.96, 0.98, 1.00])
    axes[1].set_xlabel(r"$q = \max(q^{+}, q^{-})$")
    axes[1].set_title(f"{len(cases)} cases near 0.95", loc="left")
    axes[1].grid(axis="x", alpha=0.6)
    fig.legend(handles=[Line2D([0], [0], color=GRAY, marker="o", mfc="white", lw=0, label="Main priors"),
                        Line2D([0], [0], color=GRAY, marker="D", lw=0, label="Wider priors"),
                        Line2D([0], [0], color=GRAY, lw=1, label="Bars show ±2 MCSE")],
               loc="lower center", bbox_to_anchor=(0.55, -0.005), ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=2.3)
    save(fig, "prior_sensitivity")


def main():
    style()
    if not Path("results/summary.json").exists():
        raise FileNotFoundError("Run the final evaluation before creating figures.")
    summary = json.loads(Path("results/summary.json").read_text())
    panel = load_panel("data/media.csv")
    truth = pd.read_csv("data/truth.csv", keep_default_na=False)
    truth["tau"] = pd.to_numeric(truth["tau"], errors="coerce")
    arrays = np.load("results/predictive_arrays.npz")
    events = {name: read_events(name) for name in MODEL_LABELS}
    data_examples(panel, truth)
    prior_predictive(arrays)
    posterior_predictive(pd.read_csv("results/ppc_checks.csv"))
    effect_intervals(events)
    future_comparison(summary, events)
    prior_sensitivity(events)
    print("Created six figures, each in PDF and PNG format.", flush=True)


if __name__ == "__main__":
    main()
