"""Plot how spreading partner mass across columns changes pair inclusion."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from column_spread_pilot import preflight, run_trials
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from plot_proposal_pilot import BAND, GRID, MUTED, NAVY, ORANGE, TEAL, TOLERANCE


def percent_axis(ax, ticks):
    ax.set_axisbelow(True)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=MUTED)


def plot_preflight(results, output):
    near, separated = results["near tie"], results["separated"]
    fig = plt.figure(figsize=(9, 7.6))
    fig.text(
        0.06,
        0.955,
        "Which pairs does the column-spread proposal cover?",
        color=NAVY,
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.912,
        "Inclusion is the chance of sampling a pair among 1,024 distinct evaluations.",
        color=MUTED,
        fontsize=10.5,
    )
    fig.text(
        0.06,
        0.842,
        f"Near tie  ·  The top {len(near.rank_share)} pairs carry "
        f"{sum(near.rank_share):.2%} of the evidence",
        color=NAVY,
        fontsize=13,
        fontweight="bold",
    )

    top = fig.add_gridspec(
        1,
        3,
        left=0.12,
        right=0.96,
        top=0.775,
        bottom=0.418,
        wspace=0.19,
        width_ratios=[0.88, 1, 1],
    )
    rows = np.arange(len(near.rank_share))
    series = [
        (near.rank_share, "Exact evidence share", NAVY, [0, 0.1, 0.2], 0.25),
        (near.rank_rho["residual"], "Residual inclusion", ORANGE, [0, 0.5, 1], 1),
        (near.rank_rho["spread"], "Column-spread inclusion", TEAL, [0, 0.5, 1], 1),
    ]
    for col, (values, title, color, ticks, limit) in enumerate(series):
        ax = fig.add_subplot(top[col])
        percent_axis(ax, ticks)
        ax.set_title(title, loc="left", color=color, fontsize=10.5, pad=8)
        ax.barh(rows, values, height=0.59, color=color)
        ax.set_yticks(rows, rows + 1 if col == 0 else [])
        if col == 0:
            ax.set_ylabel("Evidence rank", color=MUTED, fontsize=10)
        ax.set_xlim(0, limit * 1.02)
        ax.set_ylim(len(rows) - 0.49, -0.58)
        for y, value in zip(rows, values, strict=True):
            inside = value > 0.74 * limit
            ax.text(
                value + (-0.02 if inside else 0.02) * limit,
                y,
                f"{value:.2%}",
                ha="right" if inside else "left",
                va="center",
                fontsize=9.1,
                color="white" if inside else NAVY,
            )

    peak = separated.rank_share[0]
    fig.text(
        0.06,
        0.323,
        f"Separated  ·  One pair carries {peak:.2%} of the evidence",
        color=NAVY,
        fontsize=13,
        fontweight="bold",
    )
    ax = fig.add_axes((0.245, 0.132, 0.71, 0.137))
    percent_axis(ax, [0, 0.25, 0.5, 0.75, 1])
    threshold = peak * np.exp(-TOLERANCE)
    ax.axvline(threshold, color=NAVY, lw=1.2, ls=(0, (3, 2)), zorder=3)
    ax.text(
        threshold,
        1.065,
        f"{threshold:.1%} needed on a hit",
        transform=ax.get_xaxis_transform(),
        ha="center",
        fontsize=9.2,
        color=NAVY,
    )
    arms = [
        ("control", "Uniform partner", MUTED),
        ("residual", "Residual", ORANGE),
        ("spread", "Column spread", TEAL),
    ]
    for row, (name, _label, color) in enumerate(arms):
        value = separated.rank_rho[name][0]
        ax.hlines(row, 0, value, color=color, linewidth=2)
        ax.plot(value, row, "o", ms=7, color=color, clip_on=False, zorder=4)
        # Keep the label within the axis for very high inclusion.
        inside = value > 0.90
        ax.annotate(
            f"{value:.2%}",
            (value, row),
            xytext=(-8 if inside else 8, 5),
            textcoords="offset points",
            ha="right" if inside else "left",
            color=color,
            fontsize=10,
            fontweight="bold",
        )
    ax.set_yticks(range(len(arms)), [arm[1] for arm in arms])
    ax.set(xlim=(0, 1.01), ylim=(2.65, -0.63))
    ax.set_xlabel(
        "Inclusion probability of the highest-evidence pair",
        color=NAVY,
        fontsize=10,
        labelpad=5,
    )
    fig.text(
        0.06,
        0.032,
        "On this spectrum, a hit can fall within ±0.25 nat "
        "only if inclusion reaches the dashed line.",
        fontsize=9.4,
        color=MUTED,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_trials(trials, output, *, title="Does column spreading recover the evidence?"):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    fig.subplots_adjust(left=0.14, right=0.95, top=0.745, bottom=0.18, hspace=0.75)
    fig.text(
        0.06,
        0.945,
        title,
        fontsize=18,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.06,
        0.891,
        "Each point is an independent estimate on the same fixed spectrum.",
        fontsize=11,
        color=MUTED,
    )
    for ax, (case_name, case) in zip(axes, trials.items(), strict=True):
        errors = np.asarray(case.errors)
        runs = np.arange(1, len(errors) + 1)
        p90 = np.percentile(abs(errors), 90)
        inside = np.count_nonzero(abs(errors) <= TOLERANCE)
        ax.set_title(
            case_name.capitalize(),
            loc="left",
            color=NAVY,
            fontsize=13,
            fontweight="bold",
            pad=9,
        )
        ax.set_title(
            f"90th percentile |error|  {p90:.4g} nat    ·    "
            f"{inside}/{len(runs)} within tolerance",
            loc="right",
            color=MUTED,
            fontsize=9.6,
            pad=10,
        )
        ax.axhspan(-TOLERANCE, TOLERANCE, color=BAND)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        for hits, marker, color in [(True, "o", TEAL), (False, "x", ORANGE)]:
            keep = case.hits == hits
            ax.scatter(
                runs[keep],
                errors[keep],
                marker=marker,
                color=color,
                s=25,
                linewidths=1.1,
                zorder=3,
            )
        low = min(-TOLERANCE * 1.22, errors.min() * 1.3)
        high = max(TOLERANCE * 1.22, errors.max() * 1.3)
        ax.set_yscale("symlog", linthresh=TOLERANCE)
        ticks = [
            x
            for x in [-100, -25, -5, -1, -0.25, 0, 0.25, 1, 5, 25, 100]
            if low <= x <= high
        ]
        ax.set_yticks(ticks, [f"{x:g}".replace("-", "−") for x in ticks])
        ax.set(xlim=(0.4, len(runs) + 0.6), ylim=(low, high))
        ax.set_ylabel("Log error (nats)", fontsize=10, color=NAVY)
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, len(runs)])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(GRID)
        ax.tick_params(axis="both", colors=MUTED, labelsize=9, length=2)
    axes[-1].set_xlabel("Integration run", color=NAVY, fontsize=10)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                color=TEAL,
                label="Sampled a dominant-set pair",
            ),
            Line2D(
                [],
                [],
                marker="x",
                ls="none",
                color=ORANGE,
                label="Missed the dominant set",
            ),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.50, 0.065),
        handlelength=1.05,
        fontsize=10,
        labelcolor=NAVY,
    )
    fig.text(
        0.06,
        0.028,
        "Error = estimated − exact log evidence. "
        "Each axis is logarithmic outside the shaded ±0.25-nat band.",
        color=MUTED,
        fontsize=9.3,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="directory for the PNG figures")
    parser.add_argument("--oracle-cache", type=Path, help="existing scoring oracle")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid, weights, results = preflight(args.oracle_cache)
    plot_preflight(results, args.output_dir / "column-spread-inclusion.png")
    trials = run_trials(grid, weights, results)
    plot_trials(trials, args.output_dir / "column-spread-errors.png")


if __name__ == "__main__":
    main()
