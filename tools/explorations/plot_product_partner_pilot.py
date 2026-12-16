"""Plot product-proposal coverage and, when permitted, live evidence errors."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from column_spread_pilot import report_trials
from plot_column_spread_pilot import plot_trials
from plot_proposal_pilot import GRID, MUTED, NAVY, ORANGE, TEAL
from product_partner_pilot import preflight, rules_out_trials, run_trials
from proposal_pilot import BUDGET


def plot_preflight(diagnostics, output):
    """Order pairs by exact evidence and show how proposal mass is allocated."""
    near = diagnostics["near tie"]
    separated = diagnostics["separated"]
    fig = plt.figure(figsize=(10, 7.4))
    fig.text(
        0.045,
        0.946,
        "Which redshift pairs move up the ranking?",
        fontsize=18,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.045,
        0.90,
        "Both proposals spread each partner redshift’s mass across eight columns "
        f"and sample {BUDGET:,} distinct pairs.",
        fontsize=10.2,
        color=MUTED,
    )
    ax = fig.add_axes((0.043, 0.118, 0.914, 0.75))
    ax.set(xlim=(0, 100), ylim=(len(near.share) + 2.2, -2.95))
    ax.axis("off")

    def label(x, y, text, color=NAVY, align="left", size=10, bold=False):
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

    label(0, -2.5, "Evidence rank", MUTED, size=9.5)
    label(17, -2.5, "Redshifts", MUTED, "center", 9.5)
    label(35.5, -2.5, "Exact share", MUTED, "right", 9.5)
    label(50.5, -2.5, "Redshift block rank", NAVY, "center", 10.5, True)
    label(81, -2.5, "Pair inclusion probability", NAVY, "center", 10.5, True)
    for x, name, color in [
        (45, "Additive", ORANGE),
        (56, "Product", TEAL),
        (89, "Additive", ORANGE),
        (99, "Product", TEAL),
    ]:
        label(x, -1.78, name, color, "right", 9.5, True)
    for x, tick in [(61, "0%"), (70, "50%"), (79, "100%")]:
        label(x, -1.78, tick, MUTED, "center", 8.5)
    ax.axhline(-1.25, color=GRID, lw=1.1)

    for case, title, first in [
        (near, "Near tie", 0),
        (separated, "Separated", len(near.share) + 1.25),
    ]:
        label(0, first - 0.76, title, NAVY, size=11.5, bold=True)
        for x in (61, 70, 79):
            ax.vlines(
                x, first - 0.37, first + len(case.share) - 0.63, color=GRID, lw=0.8
            )
        for index, share in enumerate(case.share):
            y = first + index
            z1, z2 = case.redshifts[index]
            label(3.0, y, str(index + 1), MUTED, "right")
            label(17, y, f"{z1:.4f}    {z2:.4f}", NAVY, "center", 9.3)
            label(35.5, y, f"{share:.2%}", NAVY, "right")
            label(45, y, str(case.block_rank["spread"][index]), ORANGE, "right")
            label(50, y, "→", MUTED, "center")
            label(56, y, str(case.block_rank["product"][index]), TEAL, "right")
            for arm, color, offset, x in [
                ("spread", ORANGE, -0.12, 89),
                ("product", TEAL, 0.12, 99),
            ]:
                rho = case.rho[arm][index]
                ax.hlines(y + offset, 61, 61 + 18 * rho, color=color, linewidth=4)
                label(x, y, f"{rho:.2%}", color, "right", 9.3)
    ax.axhline(len(near.share) - 0.42, color=GRID, lw=1.1)
    fig.text(
        0.045,
        0.073,
        "Each list covers at least 90% of the exact evidence. "
        "Repeated redshifts identify distinct column combinations.",
        color=MUTED,
        fontsize=9.2,
    )
    fig.text(
        0.045,
        0.042,
        "Block rank 1 has the most proposal mass across its 64 column combinations. "
        "Inclusion is the chance of drawing the individual pair.",
        color=MUTED,
        fontsize=9.2,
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
    grid, weights, results, diagnostics = preflight(args.oracle_cache)
    plot_preflight(diagnostics, args.output_dir / "product-partner-inclusion.png")
    if rules_out_trials(diagnostics) or args.preflight_only:
        return
    trials = run_trials(grid, weights, results, diagnostics)
    report_trials(trials)
    plot_trials(
        trials,
        args.output_dir / "product-partner-errors.png",
        title="Does multiplying transmissions recover the evidence?",
    )


if __name__ == "__main__":
    main()
