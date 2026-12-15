"""Plot the saved fixed-spectrum and fresh-sightline results without resampling."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_block_pilot import header
from plot_proposal_pilot import BAND, GRID, MUTED, NAVY, ORANGE, TEAL, TOLERANCE
from proposal_pilot import BUDGET, REPEATS

ARMS = {"control": ORANGE, "H3-B": NAVY, "H3-B8": TEAL, "H4": "#69579B"}
GEOMETRIES = ("Original near-tie geometry", "Separated geometry")


def fmt(value):
    """Keep small errors distinct from numerical zero."""
    if value < 1e-12:
        return "<1e-12"
    if value < 1e-4:
        return f"{value:.2e}"
    return f"{value:.5f}"


def panel(fig, geometry, x, width, columns):
    """Align a horizontal dot plot and a numerical table for each geometry."""
    top = (0.764, 0.379)[geometry]
    height = 0.24
    fig.text(
        0.05,
        top + 0.025,
        GEOMETRIES[geometry],
        color=NAVY,
        fontsize=12.5,
        fontweight="bold",
    )
    for pos, title in columns.items():
        fig.text(pos, top + 0.025, title, ha="center", color=MUTED, fontsize=9.8)
    ax = fig.add_axes((x, top - height, width, height), facecolor="#F5F7F9")
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", labelsize=9, pad=6, colors=MUTED, length=0)

    def row(center, values, color):
        y = top - height * center
        for px, text in values.items():
            fig.text(
                px,
                y,
                text,
                ha="center",
                va="center",
                color=color,
                fontsize=10.2,
                fontweight="bold",
            )

    return ax, row


def plot_errors(results, output):
    """Show one signed error per independent sightline and method."""
    fig = header(
        "How accurate is one estimate on a new sightline?",
        f"{REPEATS} fresh sightlines per geometry   ·   {BUDGET:,} distinct pairs "
        "per estimate   ·   Shading marks the ±0.25-nat target",
    )
    for g in range(len(GEOMETRIES)):
        columns = {
            0.627: "P90 |error|",
            0.747: "Within ±0.25",
            0.85: "Misses",
            0.93: "Flips",
        }
        ax, row = panel(fig, g, 0.147, 0.413, columns)
        ax.set_ylim(len(ARMS) - 0.5, -0.5)
        ax.set_xscale("symlog", linthresh=TOLERANCE, linscale=1.5)
        ax.axvspan(-TOLERANCE, TOLERANCE, color=BAND)
        ax.axvline(0, color=MUTED, lw=0.9)
        errors = results["errors"][g]
        for j, (arm, color) in enumerate(ARMS.items()):
            hit = results["hits"][g, j]
            flips = results["flips"][g, j]
            y = j + np.linspace(-0.32, 0.32, REPEATS)
            ax.scatter(
                errors[j, hit],
                y[hit],
                color=color,
                s=16,
                linewidths=0.5,
                edgecolors="white",
                alpha=0.84,
                zorder=3,
            )
            ax.scatter(
                errors[j, ~hit],
                y[~hit],
                color=color,
                s=17,
                linewidths=1,
                marker="x",
                zorder=4,
            )
            absolute = abs(errors[j])
            row(
                (j + 0.5) / len(ARMS),
                {
                    0.092: "Control" if arm == "control" else arm,
                    0.627: fmt(np.percentile(absolute, 90)),
                    0.747: f"{np.count_nonzero(absolute <= TOLERANCE)}/{REPEATS}",
                    0.85: str(np.count_nonzero(~hit)),
                    0.93: str(flips.sum()),
                },
                color,
            )
        ax.margins(x=0.06)
        low, high = ax.get_xlim()
        ticks = [
            v for v in [-100, -10, -1, -0.25, 0, 0.25, 1, 10, 100] if low <= v <= high
        ]
        ax.set_xticks(ticks, [f"{v:g}".replace("-", "−") for v in ticks])
        ax.minorticks_off()
    fig.text(
        0.05,
        0.026,
        "Estimated minus exact log evidence in nats. The horizontal scale is "
        "logarithmic outside ±0.25.\n"
        "Crosses mark D90 misses. Flips count M1/M2 reversals.",
        color=MUTED,
        fontsize=9.8,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_comparison(results, output):
    """Contrast integration repeats at one spectrum with varying flux and draw."""
    fig = header(
        "Do the fixed-spectrum results carry over?",
        "Fixed uses 32 integration draws on one spectrum. Fresh uses one draw on "
        "each of 32 independent spectra.",
    )
    for g in range(len(GEOMETRIES)):
        columns = {0.67: "Median", 0.785: "P90", 0.906: "Within ±0.25"}
        ax, row = panel(fig, g, 0.227, 0.38, columns)
        ax.set_ylim(5.55, -0.55)
        ax.axvspan(0, TOLERANCE, color=BAND)
        ax.axvline(TOLERANCE, color=MUTED, ls=(0, (3, 2)), lw=1)
        for j, arm in enumerate(ARMS):
            if arm == "control":
                continue
            color = ARMS[arm]
            center = 2 * (j - 1) + 0.5
            row((center + 0.55) / 6.1, {0.086: arm}, color)
            for k, (name, key) in enumerate(
                [("Fixed", "fixed_errors"), ("Fresh", "errors")]
            ):
                absolute = abs(results[key][g, j])
                median, p90 = np.percentile(absolute, [50, 90])
                y = center + (-0.4 if k == 0 else 0.4)
                ink = MUTED if k == 0 else color
                ax.hlines(y, median, p90, color=ink, lw=1.8)
                ax.plot(
                    median, y, marker="o", ms=5, mec=ink, mfc="white", clip_on=False
                )
                ax.plot(p90, y, marker="D", ms=4.4, color=ink, clip_on=False)
                row(
                    (y + 0.55) / 6.1,
                    {
                        0.167: name,
                        0.67: fmt(median),
                        0.785: fmt(p90),
                        0.906: f"{np.count_nonzero(absolute <= TOLERANCE)}/{REPEATS}",
                    },
                    ink,
                )
            if j < 3:
                ax.axhline(center + 1, color=GRID, lw=0.8)
        if g == 1:
            # Accommodate both numerical zero and the much larger threshold.
            ax.set_xscale("symlog", linthresh=1e-12)
            ax.set_xticks(
                [0, 1e-10, 1e-7, 1e-4, TOLERANCE],
                ["0", "1e−10", "1e−7", "1e−4", "0.25"],
            )
            ax.minorticks_off()
        ax.margins(x=0.06)
    fig.text(
        0.05,
        0.026,
        "Circles mark median absolute log-evidence error in nats. Diamonds mark P90. "
        "The dashed line marks 0.25 nat.\n"
        "The lower panel uses a logarithmic scale above 1e−12 nat.",
        color=MUTED,
        fontsize=9.6,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="NPZ summary from fresh_pilot.py")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.results, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["arms"], list(ARMS))
        values = {k: data[k] for k in ("errors", "fixed_errors", "hits", "flips")}
    if any(v.shape != (2, len(ARMS), REPEATS) for v in values.values()):
        raise ValueError("expected two geometries with 32 replicates per design")
    plot_errors(values, args.output_dir / "fresh-errors.png")
    plot_comparison(values, args.output_dir / "fresh-comparison.png")


if __name__ == "__main__":
    main()
