"""Plot the H3 inclusion checks and signed errors from fixed-grid replays."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from block_pilot import N_BLOCKS
from block_pilot import main as run_pilot
from matplotlib.ticker import MaxNLocator
from plot_proposal_pilot import BAND, GRID, MUTED, NAVY, ORANGE, TEAL, TOLERANCE
from proposal_pilot import BUDGET, REPEATS

ARMS = {"H1": NAVY, "H3-A": ORANGE, "H3-B": TEAL}


def header(title, subtitle):
    fig = plt.figure(figsize=(10, 7))
    fig.text(0.05, 0.93, title, fontsize=18, color=NAVY, fontweight="bold")
    fig.text(0.05, 0.878, subtitle, fontsize=10.5, color=MUTED)
    return fig


def plot_preflight(diagnostics, output):
    """Compare block ranks and individual inclusion for the same leading pairs."""
    near, separated = diagnostics["near tie"], diagnostics["separated"]
    shares = near["H1"]["share"]
    fig = header(
        "Which redshift blocks get full coverage?",
        "H3-A ranks blocks by H1 proposal mass. H3-B sums exponentiated product "
        "scores. Each takes the top four.",
    )
    ax = fig.add_axes((0.05, 0.25, 0.90, 0.58))
    ax.set(xlim=(0, 100), ylim=(len(shares) - 0.5, -2.55))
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
    label(29, -2.2, "Block rank", bold=True, size=11)
    label(70, -2.2, "Pair inclusion probability", bold=True, size=11)
    label(0, -1.2, "Pair", MUTED, align="left")
    label(16.5, -1.2, "Exact share", MUTED, align="right")
    for arm, x in [("H3-A", 24), ("H3-B", 34)]:
        label(x, -1.2, arm, ARMS[arm], bold=True)
    for arm, x in zip(ARMS, (42, 62, 82), strict=True):
        label(x + 9, -1.2, arm, ARMS[arm], bold=True)
    ax.axhline(-0.6, color=GRID)
    for i, share in enumerate(shares):
        if i == 1:
            ax.axhspan(i - 0.5, i + 0.5, color="#FFF1D7")
        elif i % 2:
            ax.axhspan(i - 0.5, i + 0.5, color="#F2F6F8")
        label(3.5, i, str(i + 1), align="right")
        label(16.5, i, f"{share:.2%}", align="right")
        for arm, x in [("H3-A", 24), ("H3-B", 34)]:
            rank = near[arm]["rank"][i]
            forced = rank <= N_BLOCKS
            label(x, i, str(rank), ARMS[arm] if forced else MUTED, bold=forced)
        for arm, x in zip(ARMS, (42, 62, 82), strict=True):
            rho = near[arm]["rho"][i]
            ax.hlines(i, x, x + 9, color=GRID, lw=6)
            ax.hlines(i, x, x + 9 * rho, color=ARMS[arm], lw=6)
            label(x + 18, i, f"{rho:.2%}", align="right", size=9.5)

    fig.text(
        0.05,
        0.194,
        f"These {len(shares)} pairs carry {sum(shares):.2%} of near-tie evidence. "
        "Bold ranks identify blocks sampled in full (64 pairs each).",
        color=MUTED,
        fontsize=9.8,
    )
    fig.text(
        0.05,
        0.119,
        "Near-tie evidence in the four selected blocks",
        color=NAVY,
        fontsize=11.5,
        fontweight="bold",
    )
    for arm, x in [("H3-A", 0.61), ("H3-B", 0.80)]:
        fig.text(
            x,
            0.119,
            f"{arm}   {near[arm]['covered']:.2%}",
            color=ARMS[arm],
            fontsize=11.5,
            fontweight="bold",
        )
    peak = separated["H1"]["share"][0]
    inclusions = "    ".join(f"{arm}  {separated[arm]['rho'][0]:.2%}" for arm in ARMS)
    fig.text(
        0.05,
        0.055,
        f"Separated   ·   Peak pair ({peak:.2%} of evidence) inclusion    {inclusions}",
        color=MUTED,
        fontsize=10.2,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_trials(trials, output):
    """Show every cached replay and the same accuracy checks as the pilot."""
    fig = header(
        "Does full block coverage improve the evidence estimate?",
        f"{REPEATS} replays per design and spectrum   ·   {BUDGET:,} distinct pairs "
        "per replay   ·   Zero live likelihood calls",
    )
    for case, top in [("near tie", 0.745), ("separated", 0.365)]:
        rows = trials[case]
        ax = fig.add_axes((0.132, top - 0.215, 0.553, 0.215))
        fig.text(
            0.05,
            top + 0.025,
            "Near tie" if case == "near tie" else "Separated   ·   Zoomed scale",
            fontsize=12.5,
            color=NAVY,
            fontweight="bold",
        )
        for x, title in [(0.77, "P90 |error|"), (0.91, "Within ±0.25")]:
            fig.text(x, top + 0.025, title, ha="center", fontsize=10, color=MUTED)
        ax.axhspan(-0.5, len(rows) - 0.5, color="#F5F7F9")
        ax.axvspan(-TOLERANCE, TOLERANCE, color=BAND)
        ax.axvline(0, color=MUTED, lw=0.9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", labelsize=9, length=0, pad=6, colors=MUTED)
        for i, (arm, result) in enumerate(rows.items()):
            errors = result.errors
            p90 = np.percentile(abs(errors), 90)
            inside = np.count_nonzero(abs(errors) <= TOLERANCE)
            ax.scatter(
                errors,
                i + np.linspace(-0.31, 0.31, len(errors)),
                color=ARMS[arm],
                s=23,
                linewidths=0.5,
                edgecolors="white",
                alpha=0.83,
                zorder=3,
            )
            y = top - 0.215 * (i + 0.5) / len(rows)
            for x, text in [
                (0.082, arm),
                (0.77, f"{p90:.5f}" if p90 >= 1e-5 else f"{p90:.2e}"),
                (0.91, f"{inside}/{len(errors)}"),
            ]:
                fig.text(
                    x,
                    y,
                    text,
                    ha="center",
                    va="center",
                    color=ARMS[arm],
                    fontsize=11,
                    fontweight="bold",
                )
        all_errors = np.concatenate([r.errors for r in rows.values()])
        low, high = min(all_errors.min(), 0), max(all_errors.max(), 0)
        pad = 0.06 * (high - low)
        ax.set_xlim(low - pad, high + pad)
    fig.text(
        0.05,
        0.043,
        "Horizontal position shows estimated minus exact log evidence in nats. "
        "Blue shading marks the ±0.25-nat target.",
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
    plot_preflight(diagnostics, args.output_dir / "block-inclusion.png")
    if trials:
        plot_trials(trials, args.output_dir / "block-errors.png")


if __name__ == "__main__":
    main()
