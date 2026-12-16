"""Plot pooled and conditional error diagnostics from the saved 2 × 2 replay."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from factorial_pilot import ARMS, GEOMETRIES, LARGE, SEEDS, TOLERANCE, metrics
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from plot_block_pilot import header
from plot_proposal_pilot import BAND, GRID, MUTED, NAVY, ORANGE, TEAL
from proposal_pilot import BUDGET, REPEATS

COLORS = {"H3-B": NAVY, "H3-B8": TEAL, "H4": "#69579B", "H4-B8": ORANGE}


def number(value):
    """Preserve the sign of small errors in the separated geometry."""
    text = f"{value:.2e}" if 0 < abs(value) < 0.001 else f"{value:.4f}"
    return text.replace("e-0", "e-").replace("-", "−")


def plot_tails(errors, flips, odds, output):
    """Compare signed ranges and absolute quantiles with equal draws per flux."""
    fig = header(
        "How large are the errors in log evidence?",
        f"{REPEATS} fixed spectra × {SEEDS} draws per method and geometry   ·   "
        f"{BUDGET:,} distinct pairs per draw   ·   Errors in nats",
    )
    columns = {
        "Min": 0.477,
        "Mean": 0.577,
        "Max": 0.677,
        "P90": 0.774,
        "P99": 0.862,
        "Flips": 0.943,
    }
    for g, geometry in enumerate(GEOMETRIES):
        top, height = (0.759, 0.379)[g], 0.238
        fig.text(
            0.05,
            top + 0.032,
            geometry.capitalize() + " pairs",
            color=NAVY,
            fontsize=12.5,
            fontweight="bold",
        )
        for col, x in columns.items():
            fig.text(x, top + 0.032, col, ha="center", color=MUTED, fontsize=10.3)
        ax = fig.add_axes((0.144, top - height, 0.282, height), facecolor="#F5F7F9")
        ax.set_ylim(len(ARMS) - 0.5, -0.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5, pad=6, colors=MUTED)
        if geometry == "close":
            ax.axvspan(-TOLERANCE, TOLERANCE, color=BAND)
            ax.set_xticks([-1, 0, 1, 2])
        else:
            ax.set_xscale("symlog", linthresh=1e-10)
            ax.set_xticks(
                [-1e-4, -1e-8, 0, 1e-8, 1e-4], ["−1e−4", "−1e−8", "0", "1e−8", "1e−4"]
            )
            ax.minorticks_off()
        ax.axvline(0, color=MUTED, lw=0.85)
        for m, arm in enumerate(ARMS):
            row = metrics(errors[g, m], flips[g, m], odds[g, :, None])
            color = COLORS[arm]
            bounds = row["minimum"], row["maximum"]
            ax.hlines(m, *bounds, color=color, lw=1.8)
            ax.plot(bounds, [m, m], "o", color=color, ms=4)
            ax.plot(
                row["mean_signed"], m, "D", ms=6.5, color=color, mec="white", mew=0.8
            )
            y = top - height * (m + 0.5) / len(ARMS)
            fig.text(
                0.043,
                y,
                arm,
                va="center",
                color=color,
                fontsize=10.5,
                fontweight="bold",
            )
            values = [
                number(row[k])
                for k in ("minimum", "mean_signed", "maximum", "p90_abs", "p99_abs")
            ]
            values.append(str(row["m1_to_m2"] + row["m2_to_m1"]))
            for x, value in zip(columns.values(), values, strict=True):
                fig.text(
                    x,
                    y,
                    value,
                    va="center",
                    ha="center",
                    color=color,
                    fontsize=10.0,
                    fontweight="bold",
                )
        ax.margins(x=0.07)
    fig.text(
        0.05,
        0.025,
        "Lines span signed errors (estimated minus exact). Diamonds mark the mean. "
        "P90 and P99 use absolute errors.\n"
        "Shading marks ±0.25 nat. The lower axis is logarithmic outside ±1e−10. "
        "Flips count M1/M2 reversals.",
        color=MUTED,
        fontsize=9.7,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_sightlines(errors, flips, output):
    """Show each close sightline's exceedance and reversal counts at fixed flux."""
    fig = header(
        "Which sightlines are prone to large errors?",
        f"Close pairs   ·   Counts in {SEEDS} draws on each fixed sightline   ·   "
        "Blank cells mean zero observed events",
    )
    fig.set_size_inches(10, 10)
    outcomes = {
        "|Error| > 0.25 nat": abs(errors) > TOLERANCE,
        "|Error| > 1 nat": abs(errors) > LARGE,
        "M1/M2 reversals": flips,
    }
    cmap = LinearSegmentedColormap.from_list("events", ["#D3EBE9", TEAL, NAVY])
    cmap.set_bad("#F2F5F7")
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=SEEDS)
    for j, (title, events) in enumerate(outcomes.items()):
        counts = events.sum(axis=-1).T
        ax = fig.add_axes((0.111 + 0.29 * j, 0.119, 0.275, 0.678))
        ax.imshow(
            np.ma.masked_equal(counts, 0),
            cmap=cmap,
            norm=norm,
            interpolation="none",
            aspect="auto",
        )
        ax.set_title(title, color=NAVY, fontweight="bold", fontsize=12.2, pad=13)
        ax.set_xticks(range(len(ARMS)), ARMS)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=6, labelsize=9.7)
        for arm, label in zip(ARMS, ax.get_xticklabels(), strict=True):
            label.set_color(COLORS[arm])
            label.set_weight("bold")
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        for r in range(REPEATS):
            if not j:
                ink = ORANGE if r in (12, 14, 15) else MUTED
                ax.text(
                    -0.93,
                    r,
                    str(r),
                    color=ink,
                    ha="center",
                    va="center",
                    weight="bold" if ink == ORANGE else "normal",
                    fontsize=10,
                )
            if r:
                ax.axhline(
                    r - 0.5,
                    color=GRID if r % 4 == 0 else "white",
                    lw=1.6 if r % 4 == 0 else 0.9,
                )
        for m in range(len(ARMS)):
            if m:
                ax.axvline(m - 0.5, color="white", lw=1.1)
            ax.text(
                m,
                REPEATS + 0.38,
                f"{counts[:, m].sum():,}",
                color=NAVY,
                weight="bold",
                ha="center",
                va="center",
                fontsize=10.1,
            )
        for r, m in np.argwhere(counts):
            n = counts[r, m]
            ax.text(
                m,
                r,
                str(n),
                color="white" if norm(n) >= 0.40 else NAVY,
                ha="center",
                va="center",
                weight="bold",
                fontsize=9.8,
            )
    fig.text(0.081, 0.806, "ID", color=MUTED, weight="bold", ha="center", fontsize=10)
    fig.text(
        0.073,
        0.100,
        "Total",
        color=NAVY,
        weight="bold",
        ha="center",
        va="center",
        fontsize=10,
    )
    fig.text(
        0.05,
        0.031,
        "Orange IDs mark earlier outliers. Darker cells mean "
        "more events. The first panel includes all events from the second.\n"
        "A reversal disagrees with the exact M1/M2 ordering. Even a small error "
        "can flip a near tie.",
        color=MUTED,
        fontsize=9.8,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="NPZ from factorial_pilot.py")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    with np.load(args.results, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["arms"], ARMS)
        errors, flips, odds = data["errors"], data["flips"], data["log_odds"]
    shape = (len(GEOMETRIES), len(ARMS), REPEATS, SEEDS)
    if (
        errors.shape != shape
        or flips.shape != shape
        or odds.shape != (len(GEOMETRIES), REPEATS)
        or not np.isfinite(odds).all()
        or not np.isfinite(errors).all()
    ):
        raise ValueError(
            "expected finite errors and reversal flags for the 2 × 2 replay"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_tails(errors, flips, odds, args.output_dir / "factorial-tails.png")
    plot_sightlines(errors[0], flips[0], args.output_dir / "factorial-sightlines.png")


if __name__ == "__main__":
    main()
