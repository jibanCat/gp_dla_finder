"""Reproduce the four-way redshift-ranking and budget comparison."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_block_pilot import header
from plot_proposal_pilot import BAND, GRID, MUTED, NAVY, ORANGE, TEAL, TOLERANCE
from proposal_pilot import BUDGET, REPEATS
from ranking_pilot import main as run_pilot

ARMS = {"H3-B": NAVY, "H3-B8": TEAL, "H4": "#69579B", "H2": ORANGE}


def coverage(value):
    """Avoid rounding selected shares to 100% or 0%."""
    if value > 0.9999:
        return ">99.99%"
    if value < 0.0001:
        return f"{value * 100:.2e}%"
    return f"{value:.2%}"


def plot_preflight(diagnostics, output):
    """Show how block selection changes the inclusion of each dominant pair."""
    near, separated = diagnostics["near tie"], diagnostics["separated"]
    shares = near["H3-B"]["share"]
    fig = header(
        "Does a wider cutoff recover the second pair?",
        "H3-B8 takes eight blocks in H3-B order. H3-B, H4 (continuum covariance) "
        "and H2 (M1 blend) take four each.",
    )
    ax = fig.add_axes((0.05, 0.105, 0.90, 0.72))
    n = len(shares)
    ax.set(xlim=(0, 100), ylim=(n + 3.6, -2.55))
    ax.axis("off")

    def label(x, y, text, color=NAVY, *, align="center", bold=False, size=10):
        ax.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
        )

    label(0, -2.2, "Near tie", align="left", bold=True, size=12)
    label(0, -1.2, "Pair", MUTED, align="left")
    label(16, -1.2, "Exact share", MUTED, align="right")
    ax.axhline(-0.6, color=GRID)
    for i, share in enumerate(shares):
        if i == 1:
            ax.axhspan(i - 0.5, i + 0.5, color="#FFF1D7")
        elif i % 2:
            ax.axhspan(i - 0.5, i + 0.5, color="#F2F6F8")
        label(3.5, i, str(i + 1), align="right")
        label(16, i, f"{share:.2%}", align="right")
    ax.axhline(n - 0.5, color=GRID)
    label(0, n + 0.12, "Selected share", align="left", bold=True, size=9.5)
    ax.axhline(n + 0.8, color=GRID)
    label(0, n + 1.5, "Separated", align="left", bold=True, size=12)
    label(0, n + 2.5, "Peak", align="left", size=9.5)
    label(16, n + 2.5, f"{separated['H3-B']['share'][0]:.2%}", align="right")
    label(0, n + 3.5, "Selected share", align="left", bold=True, size=9.5)
    for arm, x in zip(ARMS, (20, 41, 62, 83), strict=True):
        color = ARMS[arm]
        label(x + 8, -2.2, arm, color, bold=True, size=12)
        label(x + 8, n + 1.5, arm, color, bold=True, size=11)
        label(x, -1.2, "Rank", MUTED, size=9)
        label(x + 11.5, -1.2, "Inclusion", MUTED, size=9)
        for data, offset, summary in [
            (near, 0, n + 0.12),
            (separated, n + 2.5, n + 3.5),
        ]:
            diag = data[arm]
            for i, (rank, rho) in enumerate(
                zip(diag["rank"], diag["rho"], strict=True)
            ):
                y = i + offset
                selected = rank <= (8 if arm == "H3-B8" else 4)
                label(x, y, str(rank), color if selected else MUTED, bold=selected)
                ax.hlines(y, x + 3, x + 8.5, color=GRID, lw=6)
                ax.hlines(y, x + 3, x + 3 + 5.5 * rho, color=color, lw=6)
                label(x + 17, y, f"{rho:.2%}", align="right", size=9.3)
            label(x + 8, summary, coverage(diag["covered"]), color, bold=True)
    fig.text(
        0.05,
        0.035,
        "Bold ranks mark complete redshift blocks. Selected share is the fraction of "
        "exact evidence in those blocks.",
        fontsize=9.9,
        color=MUTED,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_trials(trials, output):
    """Show every signed error with its accuracy and model-choice diagnostics."""
    fig = header(
        "Which designs reach the log-evidence target?",
        f"{REPEATS} cached replays per design and spectrum   ·   {BUDGET:,} distinct "
        "pairs per replay   ·   Zero live M2 calls",
    )
    for case, top in [("near tie", 0.76), ("separated", 0.38)]:
        near = case == "near tie"
        rows = trials[case]
        height = 0.235
        ax = fig.add_axes((0.14, top - height, 0.46, height))
        fig.text(
            0.05,
            top + 0.027,
            "Near tie   ·   Linear scale"
            if near
            else "Separated   ·   Symmetric log scale",
            color=NAVY,
            fontsize=12.5,
            fontweight="bold",
        )
        for x, title in [
            (0.68, "P90 |error|"),
            (0.805, "Within ±0.25"),
            (0.92, "Flips"),
        ]:
            fig.text(x, top + 0.027, title, ha="center", fontsize=10, color=MUTED)
        ax.set_facecolor("#F5F7F9")
        ax.axvspan(-TOLERANCE, TOLERANCE, color=BAND)
        ax.axvline(0, color=MUTED, lw=0.9)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", labelsize=9, length=0, pad=6, colors=MUTED)
        for i, arm in enumerate(ARMS):
            errors = rows[arm].errors
            p90 = np.percentile(abs(errors), 90)
            p90_label = f"{p90:.5f}" if p90 >= 1e-5 else f"{p90:.2e}"
            inside = np.count_nonzero(abs(errors) <= TOLERANCE)
            ax.scatter(
                errors,
                i + np.linspace(-0.31, 0.31, len(errors)),
                color=ARMS[arm],
                s=18,
                linewidths=0.5,
                edgecolors="white",
                alpha=0.83,
                zorder=3,
            )
            y = top - height * (i + 0.5) / len(rows)
            for x, text in [
                (0.085, arm),
                (0.68, "<1e-12" if p90 < 1e-12 else p90_label),
                (0.805, f"{inside}/{len(errors)}"),
                (0.92, f"{rows[arm].flips.sum()}/{len(errors)}"),
            ]:
                fig.text(
                    x,
                    y,
                    text,
                    ha="center",
                    va="center",
                    color=ARMS[arm],
                    fontsize=10.6,
                    fontweight="bold",
                )
        if near:
            ax.margins(x=0.06)
        else:
            # Keep the three large negative H2 errors and the very small residuals
            # near zero visible simultaneously.
            ax.set_xscale("symlog", linthresh=1e-10, linscale=3.5)
            ax.margins(x=0.04)
            ax.minorticks_off()
            ticks = [-4, -1e-5, -1e-10, 0, 1e-10, 1e-5, 0.25]
            ax.set_xticks(ticks, [f"{x:g}".replace("-", "−") for x in ticks])
    fig.text(
        0.05,
        0.044,
        "Blue marks the ±0.25-nat target for estimated minus exact log evidence. "
        "Flips count M1/M2 reversals.",
        color=MUTED,
        fontsize=9.8,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--oracle-cache", type=Path, help="existing scoring oracle")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    options = ["--oracle-cache", str(args.oracle_cache)] if args.oracle_cache else []
    if args.preflight_only:
        options.append("--preflight-only")
    diagnostics, trials = run_pilot(options)
    plot_preflight(diagnostics, args.output_dir / "ranking-inclusion.png")
    if trials:
        plot_trials(trials, args.output_dir / "ranking-errors.png")


if __name__ == "__main__":
    main()
