"""Plot and export D3 batch summaries. Usage: python d3_report.py RUN_DIRECTORY."""

import argparse
import csv
import json
from itertools import groupby, product
from math import isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

BUDGETS = (8192, 32768)
KEYS = tuple(product(range(2), BUDGETS, range(3)))
SCOPES = ("global", "lower", "upper")
METRICS = ("ess", "top1", "top10")
COORDS = ("z1", "logN1", "z2", "logN2")
BLUE, ORANGE, GRAY = "#166880", "#a83710", "#49616a"


def batches(summary):
    """Keep all twelve scheduled attempts, including absent batches."""
    by_key = {}
    for row in summary["batches"]:
        key = tuple(row[k] for k in ("index", "n", "repeat"))
        if key not in KEYS or key in by_key:
            raise ValueError(f"Unexpected or duplicate batch {key}")
        by_key[key] = row
    return [
        by_key.get(
            (p, n, r),
            dict(index=p, n=n, repeat=r, valid=False, failures=["Missing batch"]),
        )
        for p, n, r in KEYS
    ]


def csv_row(row):
    exclude = {"probability", "quantiles", *SCOPES}
    result = {k: v for k, v in row.items() if k not in exclude}
    for name, value in zip(
        ("p_lower", "p_upper"), row.get("probability") or (), strict=False
    ):
        result[name] = value
    for scope in SCOPES:
        for key, value in (row.get(scope) or {}).items():
            result[f"{scope}_{key}"] = value
    for coord, values in zip(COORDS, row.get("quantiles") or (), strict=False):
        for q, val in zip((16, 50, 84), values, strict=False):
            result[f"{coord}_q{q}"] = val
    return {
        k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
        for k, v in result.items()
    }


def export(rows, path):
    flat = [csv_row(r) for r in rows]
    fields = [
        "index",
        "n",
        "repeat",
        "valid",
        "failures",
        "p_lower",
        "p_upper",
        *(f"{s}_{k}" for s in SCOPES for k in METRICS),
        *(f"{c}_q{q}" for c in COORDS for q in (16, 50, 84)),
        "calls",
        "wall_s",
        "cpu_s",
    ]
    extra = set().union(*(r.keys() for r in flat)) - set(fields)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields + sorted(extra), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(flat)


def finish(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def low_side(row):
    p = row.get("probability")
    if row["valid"] and p and p[0] is not None and isfinite(p[0]):
        return p[0]
    return None


def spread(rows, limit):
    values = [x for r in rows if (x := low_side(r)) is not None]
    if len(values) != len(rows):
        return f"{len(values)}/{len(rows)} valid, incomplete (limit {limit} pp)"
    return f"{100 * (max(values) - min(values)):.3f} pp  (limit {limit} pp)"


def probability(rows, decision, path):
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    fig.subplots_adjust(left=0.19, right=0.81, top=0.75, bottom=0.24)
    title = "Posterior mass below the redshift split"
    fig.text(0.045, 0.90, title, size=19, weight="bold")
    fig.text(0.045, 0.83, f"M2-0001-S20   ·   S/N 20   ·   Stability screen {decision}")
    vals = [x for r in rows if (x := low_side(r)) is not None]
    if vals:
        pad = max(0.025, (max(vals) - min(vals)) * 0.12)
        ax.set_xlim(max(0, min(vals) - pad), min(1, max(vals) + pad))
    else:
        ax.set_xlim(0, 1)
    labels = []
    for y, ((p, n), group) in enumerate(
        groupby(rows, key=lambda r: (r["index"], r["n"]))
    ):
        labels.append(f"Pilot {p}   ·   {n:,}")
        missing = []
        for r in group:
            rep, x = r["repeat"], low_side(r)
            if x is None:
                missing.append(str(rep + 1))
            else:
                ax.scatter(x, y + (rep - 1) * 0.21, color=BLUE, s=52, zorder=3)
        if missing:
            ax.text(
                1.02,
                y,
                "Incomplete R" + ", R".join(missing),
                transform=ax.get_yaxis_transform(),
                va="center",
                color=ORANGE,
            )
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.55, -0.55)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_xlabel("Probability that the red absorber has z ≤ 3.25")
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axhline(1.5, color="#dce2e4")
    large = [r for r in rows if r["n"] == BUDGETS[-1]]
    fig.text(0.045, 0.12, f"Range across all 12   {spread(rows, 5)}", weight="bold")
    fig.text(0.52, 0.12, f"Range at 32,768   {spread(large, 3)}", weight="bold")
    note = "One dot per independent batch. Repeats 1–3 run top to bottom. "
    fig.text(0.045, 0.048, note + "pp = percentage points.", size=9, color=GRAY)
    finish(fig, path)


def weight_limits(n, scope):
    ess = 400 if n == BUDGETS[0] else 1600
    return (ess, 0.01, 0.05) if scope == "global" else (ess / 4, 0.02, 0.10)


def weights(rows, decision, path):
    fig, ax = plt.subplots(figsize=(12.4, 7.3))
    fig.subplots_adjust(left=0.04, right=0.985, bottom=0.20, top=0.79)
    fig.text(0.04, 0.925, "Weight diagnostics for each batch", size=19, weight="bold")
    fig.text(
        0.04,
        0.865,
        f"M2-0001-S20   ·   Stability screen {decision}   ·   "
        "Each side uses weights normalized within that redshift region.",
    )
    ax.set_xlim(-2.65, 9.65)
    ax.set_ylim(12.25, -1.85)
    ax.set_axis_off()
    for g, heading in enumerate(
        ("All proposals", "Lower redshift side", "Upper redshift side")
    ):
        center = g * 3.25 + 1
        ax.text(center, -1.53, heading, ha="center", weight="bold", size=12)
        for j, col in enumerate(("ESS", "Largest", "Top ten")):
            ax.text(center + j - 1, -0.8, col, ha="center", size=10, color=GRAY)
    for i, row in enumerate(rows):
        y = i + (i // 3) * 0.14
        if i % 3 == 0:
            ax.axhline(y - 0.42, color="#d4dfe1", lw=0.8)
        title = f"P{row['index']}   {row['n']:,}   R{row['repeat'] + 1}"
        ax.text(-2.57, y, title, va="center", size=10)
        if not row["valid"]:
            ax.text(-2.57, y + 0.32, "Incomplete", va="center", size=7, color=ORANGE)
        for g, scope in enumerate(SCOPES):
            vals = row.get(scope) or {}
            limits = weight_limits(row["n"], scope)
            for j, (key, lim) in enumerate(zip(METRICS, limits, strict=True)):
                v = vals.get(key)
                label, color = "—", GRAY
                if v is not None and isfinite(v):
                    failed = (v < lim) if j == 0 else (v > lim)
                    label = (f"{v:,.1f}" if j == 0 else f"{v:.2%}") + (
                        " !" if failed else ""
                    )
                    color = ORANGE if failed else BLUE
                x = g * 3.25 + j
                ax.text(x, y, label, ha="center", va="center", size=10, color=color)
    ess = "At 8,192 / 32,768 draws the minimum ESS is 400 / 1,600 globally "
    fig.text(0.04, 0.127, ess + "and 100 / 400 on each side.", size=10)
    shares = "The largest weight and top ten together may reach 1% and 5% globally, "
    fig.text(0.04, 0.084, shares + "or 2% and 10% on each side.", size=10)
    flag = "! indicates a diagnostic outside its limit using unrounded values."
    fig.text(
        0.04, 0.041, flag + " A dash indicates a missing value.", size=9, color=GRAY
    )
    finish(fig, path)


def intervals(rows, ranges, path):
    """Draw the registered marginal limits alongside the raw red-side Q16."""
    fig, (ax, points) = plt.subplots(1, 2, figsize=(11.8, 5.7))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.735, bottom=0.23, wspace=0.47)
    fig.text(
        0.045, 0.903, "Stability of the marginal intervals", size=19, weight="bold"
    )
    fig.text(
        0.045,
        0.829,
        "All twelve batches   ·   Split at red absorber z = 3.25   ·   "
        "One point per batch in the right panel.",
        size=10,
        color=GRAY,
    )
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(3.5, -0.5)
    for j, values in enumerate(ranges):
        for k, v in enumerate(values):
            bad = v > 0.1
            ax.add_patch(
                plt.Rectangle(
                    (k - 0.49, j - 0.49),
                    0.98,
                    0.98,
                    facecolor="#f9e0d6" if bad else "#e5f1f4",
                )
            )
            ax.text(
                k,
                j,
                f"{v:.2%}",
                ha="center",
                va="center",
                weight="bold",
                color=ORANGE if bad else BLUE,
                size=11,
            )
    ax.set_xticks(range(3), ["16th", "50th", "84th"])
    ax.set_yticks(range(4), ["Blue z", "Blue log N", "Red z", "Red log N"])
    ax.set_xlabel("Marginal percentile", labelpad=8)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_title("Range relative to interval width", loc="left", pad=12, weight="bold")
    points.set_title(
        "Redshift of the red absorber at Q16", loc="left", pad=12, weight="bold"
    )
    for i in range(2):
        for n in BUDGETS:
            group = [r for r in rows if r["index"] == i and r["n"] == n]
            color = BLUE if i == 0 else "#644599"
            points.scatter(
                [r["probability"][0] for r in group],
                [r["quantiles"][2][0] for r in group],
                marker="o" if i == 0 else "s",
                edgecolor=color,
                facecolor=color if n == 32768 else "none",
                linewidths=1.5,
                s=61,
                label=f"P{i}    {n:,}",
                zorder=3,
            )
    points.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    points.xaxis.set_major_locator(MaxNLocator(nbins=5))
    points.ticklabel_format(axis="y", useOffset=False, style="plain")
    points.set_xlabel("Lower-side probability", labelpad=8)
    points.grid(alpha=0.23)
    points.spines[["right", "top"]].set_visible(False)
    points.legend(
        loc="lower left",
        fontsize=8.2,
        frameon=True,
        edgecolor="none",
        framealpha=0.9,
        handletextpad=0.25,
    )
    fig.text(
        0.045,
        0.088,
        "The limit is 10% of each coordinate’s narrowest "
        "central 68% width. Orange marks a breach.",
        size=10,
        weight="bold",
    )
    fig.text(
        0.045,
        0.04,
        "The two axes on the right summarize the same draws. "
        "The pattern is descriptive, without an independent reference.",
        size=9,
        color=GRAY,
    )
    finish(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_directory", type=Path)
    root = ap.parse_args().run_directory
    summary = json.loads((root / "summary.json").read_text())
    rows = batches(summary)
    export(rows, root / "d3-batches.csv")
    probability(rows, summary["decision"], root / "d3-probability.png")
    weights(rows, summary["decision"], root / "d3-weights.png")
    if "relative_ranges" in summary and all(r["valid"] for r in rows):
        intervals(rows, summary["relative_ranges"], root / "d3-quantiles.png")


if __name__ == "__main__":
    main()
