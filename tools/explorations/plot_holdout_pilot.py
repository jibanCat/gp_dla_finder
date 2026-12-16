"""Plot the locked eight-block holdout from saved results without rescoring pairs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from factorial_pilot import LARGE, SEEDS, TOLERANCE, metrics
from holdout_pilot import ARMS, CELLS
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from plot_block_pilot import header
from plot_factorial_pilot import COLORS, number
from plot_proposal_pilot import BAND, GRID, MUTED, NAVY
from proposal_pilot import BUDGET, REPEATS


def plot_tails(errors, flips, odds, output):
    """Each row uses 32 spectra with 256 independent integration draws each."""
    fig = header(
        "How well does GP ranking transfer to new sightlines?",
        f"{len(CELLS) * REPEATS} independent spectra   ·   "
        f"{SEEDS} draws per method and spectrum   ·   "
        f"{BUDGET:,} distinct pairs per draw",
    )
    columns = {
        "Min": 0.376,
        "Mean": 0.464,
        "Max": 0.552,
        "P90": 0.641,
        "P99": 0.724,
        ">0.25": 0.810,
        ">1": 0.881,
        "Flips": 0.947,
    }
    # Keep the same signed axis for all four cells and include every extreme.
    left = min(-1, np.floor(errors.min()))
    right = max(1, np.ceil(errors.max()))
    for g, cell in enumerate(CELLS):
        top = 0.769 - g * 0.164
        height = 0.101
        fig.text(
            0.043,
            top + 0.019,
            cell.replace(" ", " · "),
            fontsize=11.7,
            color=NAVY,
            fontweight="bold",
        )
        for label, x in columns.items():
            fig.text(x, top + 0.019, label, color=MUTED, ha="center", fontsize=10)
        ax = fig.add_axes((0.13, top - height, 0.197, height), facecolor="#F4F7F8")
        ax.set_ylim(len(ARMS) - 0.5, -0.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5, pad=6, colors=MUTED)
        ax.axvspan(-TOLERANCE, TOLERANCE, color=BAND)
        ax.axvline(0, color=MUTED, lw=0.75)
        for m, arm in enumerate(ARMS):
            row = metrics(errors[g, m], flips[g, m], odds[g, :, None])
            color = COLORS[arm]
            lo, hi = row["minimum"], row["maximum"]
            ax.hlines(m, lo, hi, color=color, lw=1.8)
            ax.plot([lo, hi], [m, m], "o", color=color, ms=4)
            ax.plot(row["mean_signed"], m, "D", ms=6, color=color, mec="white", mew=0.7)
            y = top - height * (m + 0.5) / len(ARMS)
            fig.text(
                0.037,
                y,
                arm,
                color=color,
                va="center",
                fontsize=10.3,
                fontweight="bold",
            )
            values = [
                number(row[k])
                for k in ("minimum", "mean_signed", "maximum", "p90_abs", "p99_abs")
            ]
            values.extend(
                [
                    f"{row['over_025']:,}",
                    f"{row['below_minus_1'] + row['above_plus_1']:,}",
                    f"{row['m1_to_m2'] + row['m2_to_m1']:,}",
                ]
            )
            for x, value in zip(columns.values(), values, strict=True):
                fig.text(
                    x,
                    y,
                    value,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9.6,
                    fontweight="bold",
                )
        ax.set_xlim(left - 0.15, right + 0.15)
        ax.set_xticks([left, 0, right] if g == len(CELLS) - 1 else [])
    fig.text(
        0.048,
        0.029,
        "Groups vary in redshift gap and column contrast. Each line spans signed "
        "log-evidence errors in nats.\n"
        "Diamonds mark means. Shading spans ±0.25 nat. Percentiles and thresholds "
        "use absolute errors.\n"
        f"Counts include M1/M2 reversals against exact odds. Each row has "
        f"{REPEATS * SEEDS:,} draws ({REPEATS} spectra × {SEEDS}).",
        color=MUTED,
        fontsize=9.8,
        linespacing=1.3,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def plot_sightlines(errors, flips, odds, output):
    """Show conditional counts at both thresholds and reversals on close pairs."""
    fig = header(
        "Do the largest errors reverse the model ranking?",
        f"Close pairs   ·   Counts in {SEEDS} draws per sightline   ·   "
        "P = H3-B8 (product)   ·   G = H4-B8 (continuum GP)",
    )
    fig.set_size_inches(10, 10)
    cmap = LinearSegmentedColormap.from_list(
        "events", [(0, "#D3EBE9"), (0.34, "#80BBB2"), (0.4, "#08786B"), (1, NAVY)]
    )
    cmap.set_bad("#F2F5F7")
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=SEEDS)
    for g, left in enumerate((0.034, 0.515)):
        ax = fig.add_axes((left, 0.112, 0.451, 0.645))
        outcomes = (abs(errors[g]) > TOLERANCE, abs(errors[g]) > LARGE, flips[g])
        counts = np.concatenate([event.sum(axis=-1).T for event in outcomes], axis=1)
        ax.imshow(
            np.ma.masked_equal(counts, 0),
            cmap=cmap,
            norm=norm,
            interpolation="none",
            aspect="auto",
        )
        ax.set(xlim=(-3.05, 5.5), ylim=(REPEATS - 0.5, -0.5))
        ax.axis("off")

        def label(x, y, text, color=MUTED, size=9.8, weight="normal", *, ax=ax):
            ax.text(
                x,
                y,
                text,
                ha="center",
                va="center",
                color=color,
                fontsize=size,
                fontweight=weight,
            )

        label(
            1.2,
            -4.45,
            CELLS[g].replace(" ", " pairs · ") + " columns",
            NAVY,
            13,
            "bold",
        )
        label(-2.66, -1.34, "ID", NAVY, 10, "bold")
        label(-1.48, -1.34, "Log odds", NAVY, 10, "bold")
        for j, heading in enumerate((">0.25", ">1", "Flips")):
            label(2 * j + 0.5, -2.72, heading, NAVY, 10.8, "bold")
            for m, arm in enumerate(ARMS):
                label(2 * j + m, -1.34, ("P", "G")[m], COLORS[arm], 10.4, "bold")
        for r in range(REPEATS):
            label(-2.66, r, str(r), NAVY)
            label(-1.48, r, f"{odds[g, r]:+.3f}".replace("-", "−"), MUTED, 9.25)
            if r:
                ax.axhline(
                    r - 0.5,
                    color=GRID if r % 4 == 0 else "white",
                    lw=1.55 if r % 4 == 0 else 0.8,
                )
        for k in range(counts.shape[1]):
            if k:
                ax.axvline(k - 0.5, color="white", lw=3.1 if k % 2 == 0 else 1.0)
            label(k, REPEATS + 0.50, f"{counts[:, k].sum():,}", NAVY, 9.45, "bold")
        label(-1.84, REPEATS + 0.50, "Total", NAVY, 10, "bold")
        for r, k in np.argwhere(counts):
            value = counts[r, k]
            label(
                k,
                r,
                str(value),
                "white" if norm(value) >= 0.375 else NAVY,
                9.65,
                "bold",
            )
    fig.text(
        0.043,
        0.025,
        "Log odds compare exact M2 to M1. A flip reverses that ranking. "
        "Thresholds use absolute log-evidence errors in nats.\n"
        "Darker cells mean more events. Blank cells mean zero observed events. "
        "IDs start at zero in each group.",
        color=MUTED,
        fontsize=9.6,
        linespacing=1.34,
    )
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="NPZ from holdout_pilot.py")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    with np.load(args.results, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["arms"], ARMS)
        np.testing.assert_array_equal(data["cells"], CELLS)
        errors, flips, odds = data["errors"], data["flips"], data["log_odds"]
    shape = (len(CELLS), len(ARMS), REPEATS, SEEDS)
    if (
        errors.shape != shape
        or flips.shape != shape
        or flips.dtype != bool
        or odds.shape != (len(CELLS), REPEATS)
        or not np.isfinite(odds).all()
        or not np.isfinite(errors).all()
    ):
        raise ValueError(
            "expected the complete holdout with finite log errors and odds"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_tails(errors, flips, odds, args.output_dir / "holdout-tails.png")
    plot_sightlines(errors, flips, odds, args.output_dir / "holdout-sightlines.png")


if __name__ == "__main__":
    main()
