"""Plot kit/score_mock.py reports: purity, completeness and column-density recovery against truth.

    python kit/plot_mock_score.py --scores LABEL=score.json [LABEL=score.json ...] --out FIGURE.png

Each score.json holds one run and the CPU production cut down to the same sightlines. The runs are
drawn in the order given; the CPU production is drawn once, from the first report (the reports of
one stage share the sightlines, so its numbers are the same in all of them).

Top row: purity and completeness in the legacy scorer's four cells, with delete-one-file jackknife
errors. Bottom row: log N_HI minus truth for selected true positives at log N_HI >= 20.0 in the
Lya + Lyb window, median and 16th to 84th percentiles, by true column density and by SNR.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CELLS = [
    ("log_nhi_20.0", "lya_only"),
    ("log_nhi_20.0", "lya_lyb"),
    ("log_nhi_20.3", "lya_only"),
    ("log_nhi_20.3", "lya_lyb"),
]
CELL_LABELS = ["≥ 20.0\nLyα", "≥ 20.0\nLyα + Lyβ", "≥ 20.3\nLyα", "≥ 20.3\nLyα + Lyβ"]
RECOVERY_CELL = ("log_nhi_20.0", "lya_lyb")
RUN_STYLES = [
    ("#257de0", "o"),
    ("#f47230", "s"),
    ("#00b894", "D"),
]  # one hue and one marker per run
REFERENCE_STYLE = ("#191919", "x")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", nargs="+", required=True, metavar="LABEL=FILE")
    parser.add_argument("--reference-label", default="CPU production")
    parser.add_argument("--title", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    labelled = [item.split("=", 1) for item in args.scores]
    if len(labelled) > len(RUN_STYLES):
        parser.error(f"at most {len(RUN_STYLES)} runs in one figure")
    reports = [
        (label, json.loads(Path(path).read_text())["cells"]) for label, path in labelled
    ]
    series = [
        (label, cells, "run", style)
        for (label, cells), style in zip(reports, RUN_STYLES)
    ]
    series.append((args.reference_label, reports[0][1], "reference", REFERENCE_STYLE))
    offsets = [0.14 * (i - (len(series) - 1) / 2) for i in range(len(series))]

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), constrained_layout=True)

    def draw(axis, x, y, low, high, colour, marker, label):
        axis.errorbar(
            x,
            y,
            yerr=(low, high),
            fmt=marker,
            color=colour,
            markersize=5,
            linewidth=1.2,
            capsize=0,
            label=label,
        )

    for axis, quantity in zip(axes[0], ("purity", "completeness")):
        for (label, cells, who, (colour, marker)), offset in zip(series, offsets):
            values = [cells[floor][who][window] for floor, window in CELLS]
            errors = [v[f"{quantity}_jackknife_error"] for v in values]
            draw(
                axis,
                [i + offset for i in range(len(CELLS))],
                [v[quantity] for v in values],
                errors,
                errors,
                colour,
                marker,
                label,
            )
        axis.set_xticks(range(len(CELLS)), CELL_LABELS)
        axis.set_ylabel(quantity.capitalize())
        axis.set_xlabel("log N_HI floor and rest-frame window")
        axis.set_title(
            "Value and delete-one-file jackknife error",
            fontsize=9,
            loc="left",
            color=MUTED,
        )
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    low = min(axis.get_ylim()[0] for axis in axes[0])
    high = max(axis.get_ylim()[1] for axis in axes[0])
    for axis in axes[0]:
        axis.set_ylim(low, high)  # one scale for both, so the two panels compare by eye

    floor, window = RECOVERY_CELL
    for axis, binning, name in zip(
        axes[1], ("by_true_log_nhi", "by_snr"), ("True log N_HI", "SNR")
    ):
        bins = list(reports[0][1][floor]["run"][window]["recovery"][binning])
        for (label, cells, who, (colour, marker)), offset in zip(series, offsets):
            stats = [
                cells[floor][who][window]["recovery"][binning][b]["log_nhi_minus_truth"]
                for b in bins
            ]
            draw(
                axis,
                [i + offset for i in range(len(bins))],
                [s["median"] for s in stats],
                [s["median"] - s["p16"] for s in stats],
                [s["p84"] - s["median"] for s in stats],
                colour,
                marker,
                label,
            )
        counts = [
            reports[0][1][floor]["run"][window]["recovery"][binning][b][
                "log_nhi_minus_truth"
            ]["n"]
            for b in bins
        ]
        axis.axhline(0.0, color=MUTED, linewidth=0.8)
        axis.set_xticks(
            range(len(bins)),
            [
                f"{b.replace('_to_', ' to ').replace('inf', '∞')}\nn = {n}"
                for b, n in zip(bins, counts)
            ],
        )
        axis.set_xlabel(name)
        axis.set_ylabel("log N_HI − truth")
        axis.set_title(
            "Selected true positives: median, 16th to 84th percentile",
            fontsize=9,
            loc="left",
            color=MUTED,
        )
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    axes[0][0].legend(frameon=False, loc="lower left")
    if args.title:
        figure.suptitle(args.title, fontsize=10, x=0.01, ha="left")
    figure.savefig(args.out, dpi=160, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
