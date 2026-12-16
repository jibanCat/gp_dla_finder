"""Reproduce the two proposal-pilot diagnostics from its 192 fixed-seed runs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from proposal_pilot import METHODS, REPEATS, dominant_pairs
from proposal_pilot import main as run_pilot
from scipy.special import logsumexp

NAVY = "#173452"
TEAL = "#08786B"
ORANGE = "#B8501F"
MUTED = "#485B69"
GRID = "#DFE6EA"
BAND = "#D9EDF0"
METHOD_LABELS = {"uniform": "Uniform", "m1": "Fixed M1", "adaptive": "Adaptive"}
TOLERANCE = 0.25


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("left", "bottom"):
        ax.spines[edge].set_color("#A5B3BB")
    ax.tick_params(colors=MUTED, labelsize=10)


def plot_errors(results, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 5.4))
    fig.subplots_adjust(left=0.12, right=0.985, top=0.77, bottom=0.23, wspace=0.18)
    fig.suptitle(
        "How far did each run miss the exact evidence?",
        x=0.04,
        y=0.975,
        ha="left",
        color=NAVY,
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.885,
        "32 runs per method and spectrum  ·  1,024 distinct pair evaluations per run",
        color=MUTED,
        fontsize=11,
    )
    # Spread the seed markers deterministically without changing their y values.
    offsets = 0.65 * (((np.arange(REPEATS) * 13) % REPEATS) / (REPEATS - 1) - 0.5)
    for ax, (name, case) in zip(axes, results.items(), strict=True):
        style_axis(ax)
        ax.set_title(
            name.capitalize(), loc="left", fontsize=13, fontweight="bold", color=NAVY
        )
        ax.set_yscale("symlog", linthresh=TOLERANCE)
        ax.set_ylim(-82, 6)
        ticks = [-60, -10, -2, -0.25, 0, 0.25, 2]
        ax.set_yticks(ticks, [f"{n:g}".replace("-", "−") for n in ticks])
        ax.axhspan(-TOLERANCE, TOLERANCE, color=BAND, zorder=0)
        if name == "near tie":
            ax.axhline(
                -case.exact_log_odds, color=NAVY, ls=(0, (4, 3)), lw=1.15, zorder=2
            )
        for j in range(len(METHODS)):
            for missed, marker, color in [(False, "o", TEAL), (True, "x", ORANGE)]:
                keep = case.misses[j] == missed
                ax.scatter(
                    j + offsets[keep],
                    case.errors[j, keep],
                    marker=marker,
                    color=color,
                    s=25,
                    linewidths=1.1,
                    zorder=3,
                    alpha=0.86,
                )
        ax.set_xticks(range(len(METHODS)), [METHOD_LABELS[m] for m in METHODS])
        ax.set_xlim(-0.48, len(METHODS) - 0.52)
    axes[0].set_ylabel("Estimated − exact log evidence (nats)", color=NAVY, fontsize=11)
    keys = [
        Line2D(
            [], [], color=TEAL, linestyle="none", marker="o", label="Hit dominant set"
        ),
        Line2D(
            [],
            [],
            color=ORANGE,
            linestyle="none",
            marker="x",
            label="Missed dominant set",
        ),
        Patch(facecolor=BAND, label="±0.25-nat target"),
    ]
    fig.legend(
        handles=keys,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.078),
        ncol=3,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.5,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.045,
        "Below the dashed line, M1 wins on the near tie. All separated runs select M2.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.011,
        "Vertical scale is linear inside the shaded band and logarithmic outside it.",
        color=MUTED,
        fontsize=9,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_concentration(results, output):
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.76, bottom=0.23)
    fig.suptitle(
        "How many pairs carry 90% of the evidence?",
        x=0.04,
        y=0.972,
        ha="left",
        color=NAVY,
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.87,
        "Exact enumeration of 27,840 admissible pairs per spectrum",
        color=MUTED,
        fontsize=11,
    )
    style_axis(ax)
    ax.axhline(0.9, ls=(0, (4, 3)), color="#687B86", lw=1.15)
    ranks = np.arange(1, 21)
    for name, case in results.items():
        scores = case.log_pair_likelihoods
        order = np.argsort(-scores, kind="stable")
        shares = np.exp(scores[order] - logsumexp(scores))
        cumulative = np.cumsum(shares[: len(ranks)])
        dominant, _ = dominant_pairs(scores)
        count = int(dominant.sum())
        color, marker = (TEAL, "o") if name == "near tie" else (NAVY, "s")
        ax.plot(
            ranks,
            cumulative,
            color=color,
            marker=marker,
            ms=4,
            lw=1.8,
            label=name.capitalize(),
        )
        ax.scatter(
            count,
            cumulative[count - 1],
            s=65,
            edgecolor=color,
            facecolor="white",
            lw=1.75,
            marker=marker,
            zorder=4,
        )
        if name == "near tie":
            label, label_at = (
                f"Near tie\n{100 * cumulative[count - 1]:.2f}% from {count} pairs",
                (12, 0.65),
            )
        else:
            label, label_at = (
                f"Separated · {100 * cumulative[count - 1]:.2f}% from {count} pair",
                (2.6, 1.095),
            )
        ax.annotate(
            label,
            xy=(count, cumulative[count - 1]),
            xytext=label_at,
            fontsize=11,
            color=color,
            fontweight="bold",
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 1.1,
                "shrinkA": 4,
                "shrinkB": 4,
            },
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    ax.set(
        xlim=(0.5, 20.5),
        ylim=(0, 1.19),
        xticks=[1, 5, 10, 15, 20],
        yticks=[0, 0.25, 0.5, 0.75, 0.9, 1],
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel(
        "Number of highest-contributing pairs included", color=NAVY, fontsize=11
    )
    ax.set_ylabel("Share of exact M2 evidence", color=NAVY, fontsize=11)
    fig.text(
        0.04,
        0.06,
        "Each curve ranks pairs separately for its spectrum. The first 20 are shown.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.023,
        "Outlined markers show the first rank reaching 90% of the full pair sum.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def print_hit_diagnostics(results):
    print("\nDominant-set hits among 32 runs, and counts restricted to those hits")
    print("spectrum   method     hits  outside ±0.25 nat  winner reversals")
    for name, case in results.items():
        for i, method in enumerate(METHODS):
            hits = ~case.misses[i]
            hit_errors = case.errors[i, hits]
            outside = np.count_nonzero(abs(hit_errors) > TOLERANCE)
            flipped = (hit_errors + case.exact_log_odds > 0) != (
                case.exact_log_odds > 0
            )
            print(
                f"{name:10s} {method:8s} {hits.sum():4} {outside:18} {flipped.sum():17}"
            )
    case = results["separated"]
    adaptive = METHODS.index("adaptive")
    print("\nSeparated adaptive hits on the single dominant pair")
    print("seed index (zero-based)  phase       signed error (nats)")
    for rep in np.flatnonzero(~case.misses[adaptive]):
        phase = "pilot" if case.adaptive_pilot_hits[rep] else "complement"
        print(f"{rep:23}  {phase:10s} {case.errors[adaptive, rep]:+.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="directory for the two PNG files")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_pilot()
    print_hit_diagnostics(results)
    plot_errors(results, args.output_dir / "proposal-pilot-errors.png")
    plot_concentration(results, args.output_dir / "proposal-pilot-concentration.png")


if __name__ == "__main__":
    main()
