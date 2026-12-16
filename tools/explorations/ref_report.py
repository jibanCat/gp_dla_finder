"""Create the public focal record and figures using saved snapshots only."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, ScalarFormatter

INK = "#152B44"
GRAY = "#48607A"
TEAL = "#007973"
GOLD = "#B94A18"
COLORS = (TEAL, GOLD)
LABELS = ("z1", "logN1", "z2", "logN2")
LEVELS = ("Q16", "Q50", "Q84")


def export_csv(folder, rows):
    with (folder / "reference-checkpoints.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "layout",
                "percent",
                "GP_A",
                "GP_B",
                "log_total",
                "log_A",
                "log_B",
                "p_A",
                "p_B",
                "readout",
                *[f"{k}_{q}" for k in LABELS for q in LEVELS],
            ]
        )
        for row in rows:
            for readout in ("node", "volume"):
                writer.writerow(
                    [
                        row["layout"],
                        row["percent"],
                        *row["calls"],
                        row["log_mass"],
                        *row["log_regions"],
                        row["lower"],
                        1 - row["lower"],
                        readout,
                        *np.ravel(row[readout]),
                    ]
                )


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6ED", linewidth=0.8)
    ax.tick_params(colors=GRAY, labelsize=10, length=0, pad=7)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color("#B5C3CE")


def history(folder, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.27, top=0.73, wspace=0.32)
    fig.text(
        0.025,
        0.93,
        "Does the red absorber’s interval stabilize?",
        fontsize=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.025,
        0.862,
        "M2-0001-S20    /    Each layout refines the full support independently",
        fontsize=11,
        color=GRAY,
    )
    for ax, title in zip(
        axes,
        ("Mass at or below redshift 3.25", "Red absorber’s redshift Q16"),
        strict=True,
    ):
        style(ax)
        ax.set_title(title, color=INK, loc="left", weight="bold", fontsize=12, pad=13)
        ax.set_xlim(19, 106)
        ax.set_xticks([25, 50, 100], ["25%", "50%", "100%"])
        ax.set_xlabel("Share of the integration budget", color=GRAY, labelpad=8)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    axes[1].yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    for layout, color in enumerate(COLORS, 1):
        points = [r for r in rows if r["layout"] == layout]
        x = [r["percent"] for r in points]
        axes[0].plot(x, [r["lower"] for r in points], "o-", lw=2.1, ms=7, color=color)
        for name, symbol in (("node", "o-"), ("volume", "s--")):
            axes[1].plot(
                x,
                [r[name][2][0] for r in points],
                symbol,
                color=color,
                lw=1.7,
                ms=6 if name == "node" else 9,
                mfc="none" if name == "volume" else color,
            )
    p = [r["lower"] for r in rows]
    if min(p) < 0.16 < max(p):
        axes[0].axhline(0.16, ls=":", lw=1.3, color=GRAY)
        axes[0].text(48, 0.16, "16% threshold", va="bottom", color=GRAY, fontsize=9)
    for ax in axes:
        ax.margins(y=0.14)
    legend = [
        Line2D([], [], color=c, lw=3, label=f"Layout {i}")
        for i, c in enumerate(COLORS, 1)
    ]
    legend.extend(
        [
            Line2D([], [], color=INK, marker="o", label="Gauss nodes"),
            Line2D(
                [],
                [],
                color=INK,
                ls="--",
                marker="s",
                mfc="none",
                label="Volume interpolation",
            ),
        ]
    )
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.075),
        fontsize=10,
        labelcolor=INK,
    )
    fig.text(
        0.5,
        0.038,
        "Lines connect successive refinements. Checkpoints share earlier evaluations.",
        fontsize=9.5,
        color=GRAY,
        ha="center",
    )
    fig.savefig(folder / "reference-history.png", dpi=165)
    plt.close(fig)


def screen(folder, gate):
    data = np.array(
        [
            gate["log_mass_range"] / 0.01,
            *[v / 0.01 for v in gate["log_region_ranges"]],
            gate["lower_range"] / 0.002,
            *np.ravel(gate["width_ratios"]) / 0.025,
        ]
    )
    names = ["Log total mass", "Log lower mass", "Log upper mass", "Lower probability"]
    names.extend(
        f"{k}   {q}"
        for k in ("Blue z", "Blue log N", "Red z", "Red log N")
        for q in LEVELS
    )
    fig, ax = plt.subplots(figsize=(9.4, 7.6))
    fig.subplots_adjust(left=0.222, right=0.85, bottom=0.15, top=0.845)
    style(ax)
    fig.text(
        0.04,
        0.938,
        "Which stability checks failed?",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.89,
        "Both layouts, all checkpoints and both CDF readouts for each quantile",
        fontsize=10.5,
        color=GRAY,
    )
    ax.set_xscale("log")
    ax.set_xlim(min(0.1, max(0.001, data.min() * 0.7)), max(2, data.max() * 1.3))
    ax.axvline(1, ls="--", lw=1.6, color=INK, zorder=2)
    for j, v in enumerate(data):
        c = GOLD if v > 1 else TEAL
        ax.plot(max(v, ax.get_xlim()[0]), j, "o", color=c, ms=8, clip_on=False)
        ax.text(
            1.04,
            j,
            f"{v:,.0f}×" if v >= 1000 else f"{v:.3g}×",
            color=c,
            va="center",
            ha="left",
            transform=ax.get_yaxis_transform(),
            fontsize=10,
            weight="bold",
        )
    ax.set_yticks(range(len(data)), names)
    ax.invert_yaxis()
    ax.set_xticks(
        [
            10.0**i
            for i in range(-3, 8)
            if ax.get_xlim()[0] <= 10**i <= ax.get_xlim()[1]
        ],
        [
            f"{10.0**i:g}×"
            for i in range(-3, 8)
            if ax.get_xlim()[0] <= 10**i <= ax.get_xlim()[1]
        ],
    )
    ax.minorticks_off()
    ax.set_xlabel(
        "Observed range as a multiple of the allowed range  (log scale)",
        color=GRAY,
        labelpad=10,
    )
    fig.text(
        0.04,
        0.034,
        "Points to the right of the dashed line exceed their registered limit.",
        fontsize=10,
        color=GRAY,
    )
    fig.savefig(folder / "reference-screen.png", dpi=155)
    plt.close(fig)


def report(source, folder):
    data = json.loads(source.read_text())
    if data["status"] == "in progress":
        raise ValueError("Wait for the sealed result")
    folder.mkdir(parents=True, exist_ok=True)
    export_csv(folder, data["rows"])
    if data["gate"]["complete"]:
        history(folder, data["rows"])
        screen(folder, data["gate"])


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
