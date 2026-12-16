"""Plot evidence errors and conditional partner probabilities for the residual pilot."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from multiplicity import GRID_LOG_NHI
from plot_proposal_pilot import BAND, GRID, MUTED, NAVY, ORANGE, TEAL, TOLERANCE
from proposal_pilot import BUDGET, REPEATS
from residual_partner_pilot import main as run_residual_pilot

ARM_LABELS = {"control": "Uniform partner", "residual": "Residual partner"}


def style_horizontal(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=0.8, color=GRID)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0, colors=NAVY, labelsize=10)
    ax.tick_params(axis="x", colors=MUTED, labelsize=10)


def plot_signed_errors(results, output):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.6, 6.2))
    fig.subplots_adjust(left=0.225, right=0.97, top=0.80, bottom=0.225, hspace=0.58)
    fig.suptitle(
        "Does residual guidance recover the exact evidence?",
        x=0.04,
        y=0.97,
        ha="left",
        color=NAVY,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.893,
        f"Each point is one run with {BUDGET:,} distinct pair evaluations.",
        color=MUTED,
        fontsize=11,
    )
    offsets = 0.52 * (((np.arange(REPEATS) * 13) % REPEATS) / (REPEATS - 1) - 0.5)
    for ax, (case_name, case) in zip(axes, results.items(), strict=True):
        style_horizontal(ax)
        ax.set_title(
            case_name.capitalize(),
            loc="left",
            color=NAVY,
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xscale("symlog", linthresh=TOLERANCE)
        ax.axvspan(-TOLERANCE, TOLERANCE, color=BAND)
        ax.axvline(0, color=MUTED, lw=0.7)
        if case_name == "near tie":
            ax.axvline(-case.exact_log_odds, color=NAVY, dashes=(4, 3), lw=1.1)
        labels = []
        for j, (name, label) in enumerate(ARM_LABELS.items()):
            arm = case.arms[name]
            labels.append(f"{label}\n{arm.hits.sum()}/{REPEATS} hits")
            for selected, marker, color in (
                (arm.hits, "o", TEAL),
                (~arm.hits, "x", ORANGE),
            ):
                ax.scatter(
                    arm.errors[selected],
                    j + offsets[selected],
                    s=20,
                    color=color,
                    marker=marker,
                    linewidth=1.0,
                    alpha=0.82,
                    zorder=3,
                )
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(1.47, -0.47)
    ticks = [-60, -10, -2, -0.25, 0, 0.25, 2, 10]
    all_errors = np.concatenate(
        [arm.errors for case in results.values() for arm in case.arms.values()]
    )
    low, high = min(-75.0, 1.25 * all_errors.min()), max(5.0, 1.5 * all_errors.max())
    ticks = [t for t in ticks if low < t < high]
    axes[-1].set_xticks(ticks, [f"{n:g}".replace("-", "−") for n in ticks])
    axes[-1].set_xlim(low, high)
    axes[-1].set_xlabel(
        "Estimated − exact log M2 evidence (nats)", color=NAVY, fontsize=11
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                color=TEAL,
                label="Hit dominant set",
            ),
            Line2D(
                [],
                [],
                linestyle="none",
                marker="x",
                color=ORANGE,
                label="Missed dominant set",
            ),
            Patch(facecolor=BAND, label="±0.25-nat band"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=3,
        handlelength=1.15,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.053,
        "The dominant set carries 90% or more of the exact evidence.",
        color=MUTED,
        fontsize=9,
    )
    fig.text(
        0.04,
        0.026,
        "Left of the dashed line, M1 wins on the near tie. "
        "The axis is logarithmic outside the shaded band.",
        color=MUTED,
        fontsize=9,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_columns(case, output):
    rows = case.endpoint_columns
    values = np.array([row.column_probabilities for row in rows])
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    fig.subplots_adjust(left=0.22, right=0.975, top=0.67, bottom=0.30)
    fig.suptitle(
        "Why does the separated pair remain hard to find?",
        x=0.04,
        y=0.97,
        ha="left",
        color=NAVY,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.83,
        f"The oracle’s top pair carries {case.peak_share:.2%} of M2 evidence. "
        "Each row uses one endpoint as the anchor.",
        color=MUTED,
        fontsize=10,
    )
    cmap = LinearSegmentedColormap.from_list("conditional_mass", ["#EDF4F4", TEAL])
    ax.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    row_labels = []
    for y, row in enumerate(rows):
        row_labels.append(
            f"Anchor z {row.anchor_redshift:.4f}\n"
            f"Partner z {row.partner_redshift:.4f}\n"
            f"{values[y].sum():.2%} at partner z"
        )
        for x, (column, prob) in enumerate(zip(GRID_LOG_NHI, values[y], strict=True)):
            label = f"{prob:.2%}" if prob >= 0.0001 else "<0.01%"
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=9.1,
                color="white" if prob >= 0.6 else NAVY,
            )
            if column == row.partner_log_nhi:
                ax.add_patch(
                    Rectangle(
                        (x - 0.485, y - 0.47),
                        0.97,
                        0.94,
                        fill=False,
                        edgecolor=NAVY,
                        lw=2.0,
                    )
                )
    ax.set_xticks(range(values.shape[1]), [f"{v:.1f}" for v in GRID_LOG_NHI])
    ax.set_yticks(range(len(rows)), row_labels)
    ax.set_xticks(np.arange(-0.5, values.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.0)
    ax.tick_params(axis="both", which="both", length=0, colors=NAVY, labelsize=10)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_xlabel(
        r"Partner $\log_{10}(N_{\mathrm{HI}}/\mathrm{cm}^{-2})$",
        color=NAVY,
        fontsize=11,
    )
    fig.text(
        0.04,
        0.115,
        "Each cell is the residual proposal probability of that partner, "
        "normalized over all admissible partners.",
        color=MUTED,
        fontsize=9,
    )
    fig.text(
        0.04,
        0.061,
        "Outlines mark the oracle’s pair in each direction. "
        "Darker cells have higher proposal probability.",
        color=MUTED,
        fontsize=9,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="directory for the two PNG files")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = run_residual_pilot()
    plot_signed_errors(results, args.output_dir / "residual-partner-errors.png")
    plot_columns(results["separated"], args.output_dir / "residual-partner-columns.png")


if __name__ == "__main__":
    main()
