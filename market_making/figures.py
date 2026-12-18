"""Generate the README figures from saved checkpoints and exact scores."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from .experiment import ARCHIVE
from .market import Market
from .rates import OUTPUT
from .report import advantages
from .solver import solve

OUT = Path("figures")
INK, GRAY = "#162e44", "#466075"
TEAL, ORANGE, BLUE = "#00796d", "#bc4c1a", "#3256a3"


def axes_style(ax, title, xlabel):
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left", pad=15)
    ax.grid(axis="y", color="#dce4ec", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bfccd7")
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel(xlabel, labelpad=9)
    ax.set_ylim(bottom=0)


def performance(rows, steps, alphas):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.subplots_adjust(left=.065, right=.97, top=.79, bottom=.23, wspace=.23)
    fig.text(.035, .92, "How close does Q-learning get to the optimum?", fontsize=20, weight="bold")
    fig.text(.035, .035, "Expected objective gap in ticks per 100-step session. "
             "Lower is better. Lines show medians and shaded bands span five seeds.",
             color=GRAY, fontsize=10)

    def series(ax, xs, groups, label, color, style="-"):
        values = np.array([[float(r["gap"]) for r in group] for group in groups])
        ax.fill_between(xs, values.min(axis=1), values.max(axis=1),
                        color=color, alpha=.13, linewidth=0)
        ax.plot(xs, np.median(values, axis=1), style, label=label, color=color,
                marker="o", markersize=5, linewidth=2.2)

    for a, color, label in [(0, TEAL, "Baseline"), (1, BLUE, "Strong selection")]:
        groups = [[r for r in rows if r["method"] == "q" and float(r["test_alpha"]) == a
                   and int(r["sweeps"]) == k] for k in steps]
        series(left, steps, groups, label, color)
    left.set_xscale("log", base=2)
    left.set_xticks(steps, [f"{k:,}" for k in steps])
    axes_style(left, "Q-learning in its training market", "Training sweeps (log scale)")
    left.legend(frameon=False, loc="upper right")

    for method, color, style, label in [
        ("frozen_q", ORANGE, "-", "Baseline Q-learning"),
        ("q", TEAL, "-", "Retrained Q-learning"),
        ("frozen_dp", INK, "--", "Baseline DP"),
    ]:
        groups = [[r for r in rows if r["method"] == method and float(r["test_alpha"]) == a
                   and (not r["sweeps"] or int(r["sweeps"]) == steps[-1])] for a in alphas]
        series(right, alphas, groups, label, color, style)
    right.set_xticks(alphas)
    axes_style(right, f"Transfer after {steps[-1]:,} sweeps",
               "Adverse selection in test market (α)")
    right.legend(frameon=True, facecolor="white", framealpha=1, edgecolor="none",
                 loc="upper left", fontsize=9)
    fig.savefig(OUT / "performance.png", dpi=155)
    plt.close(fig)


def differences(policies, sweeps):
    m = Market()
    optimum = solve(m)
    mismatch = np.mean([advantages(optimum, p) > 0 for p in policies], axis=0)
    half_step = .5 / len(policies)
    colors = LinearSegmentedColormap.from_list(
        "disagreement", ["#f1f5f8", "#84cec4", "#137f83", "#103454"], N=len(policies) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    fig.subplots_adjust(left=.065, right=.89, top=.76, bottom=.23, wspace=.15)
    fig.text(.035, .91, "Where learned quotes differ from the optimum", fontsize=18, weight="bold")
    fig.text(.035, .035, f"Baseline market after {sweeps:,} sweeps. Each cell shows the share "
             "of seeds choosing a suboptimal quote. Tied optima count as correct.",
             color=GRAY, fontsize=9.5)
    for z, (ax, title) in enumerate(zip(axes, ("Low volatility", "High volatility"))):
        image = ax.imshow(mismatch[:, :, z].T, origin="lower", aspect="auto",
                          interpolation="nearest", cmap=colors, vmin=-half_step, vmax=1 + half_step)
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=10)
        ax.set_xlabel("Decision step", labelpad=8)
        ax.set_xticks([0, 20, 40, 60, 80, 99])
        ax.set_yticks([0, 5, 10, 15, 20], [-10, -5, 0, 5, 10])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    axes[0].set_ylabel("Inventory (lemons)")
    levels = np.linspace(0, 1, len(policies) + 1)
    bar = fig.colorbar(image, cax=fig.add_axes([.91, .23, .014, .53]),
                       ticks=levels, format=PercentFormatter(1))
    bar.outline.set_visible(False)
    fig.savefig(OUT / "policy.png", dpi=155)
    plt.close(fig)


def rate_comparison():
    with OUTPUT.with_name("rate_summary.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with OUTPUT.with_name("inventory_costs.csv").open(encoding="utf-8") as file:
        costs = {(r["scale"], r["sweeps"]): r for r in csv.DictReader(file)}
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.3))
    fig.subplots_adjust(left=.06, right=.97, top=.77, bottom=.26, wspace=.21)
    fig.text(.035, .91, "Learning speed and the cost of quote mistakes", size=19, weight="bold")
    fig.text(.035, .035, "Baseline market  /  Five paired seeds  /  "
             "Expected gap to the exact optimum in ticks per session. Lower is better.",
             color=GRAY, size=10)

    colors = {1: "#7651a2", 5: TEAL, 10: BLUE, 20: ORANGE, 40: "#697d90"}
    for c, color in colors.items():
        group = [r for r in rows if int(r["scale"]) == c and int(r["sweeps"]) >= 1024]
        steps = [int(r["sweeps"]) for r in group]
        gaps = [float(r["median_gap"]) for r in group]
        left.plot(steps, gaps, marker="o", color=color, label=f"c={c}", linewidth=2, markersize=5)
    left.axhline(float(costs["skew", ""]["gap"]), color=INK, linestyle="--", label="Skew", lw=1.5)
    left.set_xscale("log", base=2)
    left.set_xticks(steps, [f"{k:,}" for k in steps])
    axes_style(left, "Median gap by learning rate", "Training sweeps")
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False, ncol=6,
                fontsize=8.5, handlelength=1.4, handletextpad=.4, columnspacing=.9)

    selected = [costs["skew", ""], costs["20", "2048"], costs["20", "8192"]]
    x = np.arange(4)
    for i, (row, label, color) in enumerate(zip(selected, ["Skew", "2,048 sweeps", "8,192 sweeps"],
                                                [INK, ORANGE, TEAL])):
        y = [float(row[key]) for key in ("flat_loss", "one_loss", "two_loss", "three_plus_loss")]
        right.bar(x + (i - 1) * .255, y, width=.235, color=color, label=label)
    right.set_xticks(x, ["Flat", "1 lemon", "2 lemons", "3+ lemons"])
    axes_style(right, "Mean gap by position, original rate", "Absolute inventory before quoting")
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False, ncol=3, fontsize=9)
    fig.savefig(OUT / "rates.png", dpi=155)
    plt.close(fig)


def skew_comparison(rows, alphas):
    """Keep the tuned confirmation runs separate from the original market grid."""
    with OUTPUT.with_name("confirmation_scores.csv").open(encoding="utf-8") as file:
        confirmed = [r for r in csv.DictReader(file) if int(r["scale"]) == 5]
    steps = sorted({int(r["sweeps"]) for r in confirmed if int(r["sweeps"]) >= 1024})
    adjusted = {float(r["test_alpha"]): float(r["gap"]) for r in rows
                if r["method"] == "adjusted_skew"}
    original = next(float(r["gap"]) for r in rows
                    if r["method"] == "skew" and float(r["test_alpha"]) == 0)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=.06, right=.965, top=.73, bottom=.26, wspace=.23)
    fig.text(.035, .90, "How much does each strategy give up?", fontsize=19, weight="bold")
    fig.text(.035, .825, "Gap to the optimal score in ticks per session. Lower is better.",
             color=GRAY, fontsize=11)

    def learning_curve(ax, xs, groups):
        gaps = np.array([[float(r["gap"]) for r in group] for group in groups])
        ax.fill_between(xs, gaps.min(axis=1), gaps.max(axis=1), color=TEAL, alpha=.16, lw=0)
        ax.plot(xs, np.median(gaps, axis=1), "o-", lw=2.4, color=TEAL, label="Q-learning")

    learning_curve(left, steps, [[r for r in confirmed if int(r["sweeps"]) == k] for k in steps])
    left.axhline(adjusted[0.], lw=2.2, color=ORANGE, label="Adjusted skew")
    left.axhline(original, lw=1.6, ls="--", color=INK, label="Original skew")
    left.set_xscale("log", base=2)
    left.set_xticks(steps, [f"{k:,}" for k in steps])
    axes_style(left, "Baseline market  ·  c = 5", "Training sweeps (log scale)")

    learning_curve(right, alphas, [[r for r in rows if r["method"] == "q"
                                    and int(r["sweeps"]) == 2048 and float(r["test_alpha"]) == a]
                                   for a in alphas])
    right.plot(alphas, [adjusted[a] for a in alphas], "s-", color=ORANGE, lw=2.2, ms=5)
    right.set_xticks(alphas)
    axes_style(right, "Retraining  ·  c = 20, 2,048 sweeps", "Adverse selection (α)")
    fig.legend(*left.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.025, .02),
               frameon=False, ncol=3, handlelength=2.3, columnspacing=1.4)
    fig.text(.545, .058, "Q-learning shows the median and range of five seeds.", color=GRAY)
    fig.savefig(OUT / "comparison.png", dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": GRAY, "axes.titlecolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 10})
    with ARCHIVE.with_name("scores.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with np.load(ARCHIVE) as data:
        skew_comparison(rows, data["alphas"])
        performance(rows, data["sweeps"], data["alphas"])
        differences(data["policies"][0, :, -1], data["sweeps"][-1])
    rate_comparison()


if __name__ == "__main__":
    main()
