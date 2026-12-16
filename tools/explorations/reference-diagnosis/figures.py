"""Read already scored cells and archived tallies. No inference code is imported."""

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
from ref_geometry import OFFSET, active_nodes, read_region

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK = "#142b42"
GREY = "#41596e"
TEAL = "#007571"
OCHRE = "#b45018"
LIGHT = "#dae4eb"
COLORS = (TEAL, OCHRE)
CM = LinearSegmentedColormap.from_list(
    "node", ["#f1f6f7", "#b4d9d8", "#168880", "#124265", "#121634"]
)
mpl.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": LIGHT,
        "axes.titlecolor": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.formatter.useoffset": False,
    }
)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def frame(fig, title, subtitle, foot):
    fig.text(0.034, 0.936, title, weight="bold", fontsize=17)
    fig.text(0.034, 0.887, subtitle, fontsize=10.5, color=GREY)
    fig.text(0.034, 0.036, foot, fontsize=9.4, color=GREY)


def data_at(root, layout, side, state):
    f = read_region(root, layout, side)
    rows = [r for r in state["rows"] if r["layout"] == layout]
    return f, rows


def slice_mesh(ax, f, n):
    # Intersect actual live 4D boxes with one fixed plane. No new evaluation.
    parent = f["parent"][:n]
    live = np.ones(n, bool)
    live[parent[parent >= 0]] = False
    lo, hi = f["lo"][:n], f["hi"][:n]
    for j, v in [(2, 3.25945), (3, 18.07)]:
        live &= (lo[:, j] <= v) & (hi[:, j] > v)
    a, b, c, d = 3.22035, 3.22185, 18.97, 19.77
    live &= (hi[:, 0] > a) & (lo[:, 0] < b) & (hi[:, 1] > c) & (lo[:, 1] < d)
    u, v = lo[live, :2], hi[live, :2]
    rect = np.stack([u, np.c_[v[:, 0], u[:, 1]], v, np.c_[u[:, 0], v[:, 1]], u], axis=1)
    ax.add_patch(Rectangle((a, 19.32), 3.221 - a, d - 19.32, facecolor="#ffe5c6"))
    ax.add_collection(LineCollection(rect, colors="#52788a", linewidths=0.48))
    for j in [0, 1]:
        edges = np.unique(np.r_[lo[parent < 0, j], hi[parent < 0, j]])
        for x in edges:
            (ax.axvline if j == 0 else ax.axhline)(x, lw=1.5, color=INK)
    ax.set(xlim=(a, b), ylim=(c, d))
    ax.set_xticks([3.2205, 3.221, 3.2215], ["3.2205", "3.2210", "3.2215"])
    ax.set_yticks([19, 19.16, 19.32, 19.48, 19.64])
    ax.text(
        0.963,
        0.04,
        f"{len(u):,} cells",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        color=INK,
        fontsize=9,
        bbox=dict(fc="white", ec="none", alpha=0.9, pad=2),
    )


def geometry(root, state, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    fig.subplots_adjust(
        left=0.09, right=0.905, bottom=0.145, top=0.794, wspace=0.24, hspace=0.205
    )
    frame(
        fig,
        "Layout 1 gives little weight beyond the initial cuts",
        "Final Gauss contributions in fixed physical bins. Each column "
        "projects out the other absorber.",
        "White means no visible weight on this scale. Dashed orange lines "
        "mark layout 1 cuts in both rows. The views are cropped.",
    )
    xspec = [
        (2, 3.23655, 3.23855, 17.2, 18.35),
        (2, 3.25862, 3.26022, 17.2, 18.50),
        (0, 3.22066, 3.22160, 19.125, 19.535),
    ]
    titles = ("A  ·  Red absorber", "B  ·  Red absorber", "B  ·  Blue absorber")
    fig2, mesh = plt.subplots(2, 3, figsize=(12, 7.5))
    fig2.subplots_adjust(
        left=0.09, right=0.97, bottom=0.15, top=0.79, wspace=0.19, hspace=0.21
    )
    frame(
        fig2,
        "The same flank stays coarse in layout 1",
        "Region B sliced at red absorber z 3.25945 and log N 18.07. The "
        "orange area is the same physical patch in every panel.",
        "Dark lines are initial faces. Thin lines show actual leaf "
        "boundaries. Counts refer only to cells intersecting this displayed slice.",
    )
    bins = []
    for layout in (1, 2):
        full = []
        for side in (0, 1):
            f, rows = data_at(root, layout, side, state)
            p, _, w = active_nodes(f, rows[-1], side)
            full.append((p, w))
            if side:
                for j, n in enumerate(
                    [sum(f["parent"] < 0), rows[1]["cells"][1], rows[-1]["cells"][1]]
                ):
                    ax = mesh[layout - 1, j]
                    slice_mesh(ax, f, n)
                    if layout == 1:
                        ax.set_title(
                            ("Initial mesh", "50% of budget", "100% of budget")[j]
                        )
                    if j == 0:
                        ax.set_ylabel(f"Layout {layout}    /    Blue log N (dex)")
                    if layout == 2:
                        ax.set_xlabel("Blue redshift")
            for j, (axis, a, b, c, d) in enumerate(xspec):
                if int(j != 0) != side:
                    continue
                ax = axes[layout - 1, j]
                # Equal-size display pixels within each column. No kernel smoothing.
                h, x, y = np.histogram2d(
                    p[:, axis],
                    p[:, axis + 1],
                    bins=(np.linspace(a, b, 39), np.linspace(c, d, 37)),
                    weights=w,
                )
                m = ax.pcolormesh(
                    x,
                    y,
                    np.ma.masked_less(h.T, 1e-6),
                    norm=LogNorm(1e-6, 0.01),
                    cmap=CM,
                    shading="flat",
                )
                if j == 2:
                    ax.axvline(3.221, color=OCHRE, lw=1.2, ls="--")
                    ax.axhline(19.32, color=OCHRE, lw=1.2, ls="--")
                    ax.set_xticks(
                        [3.2208, 3.221, 3.2212, 3.2214],
                        ["3.2208", "3.2210", "3.2212", "3.2214"],
                    )
                else:
                    ax.axhline(18.26, color=OCHRE, lw=1.2, ls="--")
                    ax.set_xticks(
                        [3.237, 3.2375, 3.238] if j == 0 else [3.259, 3.2595, 3.26]
                    )
                if layout == 1:
                    ax.set_title(titles[j])
                if j == 0:
                    ax.set_ylabel(f"Layout {layout}    /    log N (dex)")
                if layout == 2:
                    ax.set_xlabel("Blue redshift" if j == 2 else "Red redshift")
        points, weight = (np.concatenate(items) for items in zip(*full, strict=True))
        # Registered first-crossing CDF read at illustrative dex-bin edges.
        for j, first, last in [(1, 190, 197), (3, 172, 190)]:
            for i in range(first, last):
                hit = (points[:, j] > i / 10) & (points[:, j] <= (i + 1) / 10)
                bins.append(
                    dict(
                        layout=layout,
                        absorber="blue" if j == 1 else "red",
                        lower_open=i / 10,
                        upper_closed=(i + 1) / 10,
                        weight_share=weight[hit].sum() / weight.sum(),
                    )
                )
    fig.colorbar(m, cax=fig.add_axes([0.922, 0.205, 0.013, 0.52])).set_label(
        "Scaled mass per bin"
    )
    fig.savefig(out / "geometry.png", dpi=160)
    fig2.savefig(out / "meshes.png", dpi=160)
    write_csv(out / "column-bins.csv", bins)
    plt.close("all")


def trajectory(f, rows, side):
    """Draw the registered regional sum through refinement, with no new nodes."""
    parents = f["parent"]
    n = int((parents < 0).sum())
    # Each split appends one or two positive-volume children.
    ends = np.r_[n, n + 1 + np.flatnonzero(np.diff(parents[n:])), len(parents)]
    assert len(ends) == rows[-1]["splits"][side] + 1
    active = np.zeros(len(parents), bool)
    active[:n] = True
    mass = np.bincount(
        f["owner"], weights=np.exp(f["logw"][:, :-1] + OFFSET).sum(axis=1)
    )
    checkpoints = {r["cells"][side]: r for r in rows}
    history = []
    selected = set(range(0, len(ends), 100))
    selected.update(r["splits"][side] for r in rows)
    old = n
    for j in sorted(selected):
        cur = int(ends[j])
        active[old:cur] = True
        active[parents[old:cur]] = False
        total = mass[active].sum()
        calls = np.searchsorted(f["owner"], cur) * 17
        if cur in checkpoints:
            r = checkpoints[cur]
            assert calls == r["calls"][side]
            assert abs(total - np.exp(r["log_regions"][side] + OFFSET)) < 1e-11
        history.append((calls, total))
        old = cur
    assert np.array_equal(active, f["live"])
    return np.array(history)


def mass_figure(root, state, report, out):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.5))
    fig.subplots_adjust(
        left=0.115, right=0.967, top=0.805, bottom=0.137, hspace=0.48, wspace=0.32
    )
    frame(
        fig,
        "Where the unnormalized mass diverges",
        "One scale throughout. Each recorded log contribution is shifted by "
        "+471 before exponentiation. No side is renormalized.",
        "Dots mark frozen checkpoints. The lower-right bars partition B "
        "without overlap. All differences are layout 2 minus layout 1.",
    )
    records = {(r["layout"], r["region"], r["percent"]): r for r in report["records"]}
    for side, ax in enumerate(axes[0]):
        for layout, color in enumerate(COLORS, 1):
            f, rows = data_at(root, layout, side, state)
            t = trajectory(f, rows, side)
            ax.plot(
                t[:, 0] / 1e6, t[:, 1], color=color, lw=2.1, label=f"Layout {layout}"
            )
            for r in rows:
                v = records[layout, "AB"[side], r["percent"]]["total"]["mass"]
                ax.scatter(r["calls"][side] / 1e6, v, c=color, s=28, zorder=5)
        ax.set_title(
            ("A    Redshift at or below 3.25", "B    Redshift above 3.25")[side],
            loc="left",
        )
        ax.set_xlabel("GP calls in this region (millions)")
        ax.set_ylabel("Scaled mass")
        ax.set(
            xticks=[0, 0.3, 0.6, 0.9, 1.2],
            xlim=(0, 1.25),
            ylim=(0, 0.18 if not side else 1.0),
        )
        ax.set_axisbelow(True)
        ax.grid(color=LIGHT, axis="y", lw=0.7)
        if side:
            ax.axvline((6000 + 16650 * 2) * 17 / 1e6, color=GREY, ls=":", lw=1.2)
            ax.text(0.694, 0.1, "First late split", color=GREY, fontsize=9)
        else:
            ax.legend(loc="lower right", frameon=False)
    ax = axes[1, 0]
    names = ("3445+3450", "3745+3750", "red_tail", "remainder")
    labels = ["Unsplit pair", "Late pair", "Red tail", "Other B"]
    for layout, c in enumerate(COLORS, 1):
        for j, style in enumerate(("-", "--")):
            vals = [
                records[layout, "B", p]["bins"][names[j]]["mass"] for p in (25, 50, 100)
            ]
            ax.plot(
                [25, 50, 100],
                vals,
                linestyle=style,
                color=c,
                marker="os"[j],
                label=f"L{layout}   {labels[j].lower()}",
                lw=2,
                ms=6,
            )
    ax.legend(loc="center left", frameon=False, ncol=2, fontsize=8.5)
    ax.set_title("B    Same two pairs of boxes on both grids", loc="left")
    ax.set(
        xticks=[25, 50, 100], xticklabels=["25%", "50%", "100%"], ylim=(-0.035, 0.49)
    )
    ax.set_xlabel("Budget checkpoint")
    ax.set_ylabel("Scaled mass")
    ax = axes[1, 1]

    def values(layout):
        return np.array(
            [records[layout, "B", 100]["bins"][name]["mass"] for name in names]
        )

    delta = values(2) - values(1)
    ax.barh(
        np.arange(4),
        delta,
        color=["#007973" if x >= 0 else "#b45018" for x in delta],
        height=0.52,
    )
    ax.axvline(0, color=INK, lw=0.8)
    for j, v in enumerate(delta):
        ax.text(max(0, v) + 0.002, j, f"{v:+.5f}", va="center", fontsize=9)
    ax.set(
        yticks=np.arange(4),
        yticklabels=labels,
        xlim=(-0.015, 0.112),
        xticks=[0, 0.025, 0.05, 0.075, 0.1],
    )
    ax.invert_yaxis()
    ax.set_title(f"B    Final gap of {delta.sum():.5f} in scaled mass", loc="left")
    ax.set_xlabel("Signed contribution to the final gap")
    fig.savefig(out / "mass.png", dpi=155)
    plt.close(fig)


def context(out):
    def rows(name):
        with (HERE / name).open() as f:
            return list(csv.DictReader(f))

    fits = rows("fit-warnings.csv")
    classes = rows("component-tallies.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3))
    fig.subplots_adjust(left=0.069, right=0.96, bottom=0.25, top=0.68, wspace=0.27)
    fig.text(
        0.034,
        0.92,
        "How often did earlier chains disagree?",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.034,
        0.828,
        "Archived Method B at 4,000 retained sweeps per chain. A warning "
        "means split R-hat above 1.01.",
        fontsize=10.5,
        color=GREY,
    )
    snr = [1, 2, 5, 10, 20]
    for j, ax in enumerate(axes):
        if j == 0:
            data = [
                [
                    next(
                        (int(r["warned_fits"]), int(r["fits"]))
                        for r in fits
                        if r["panel"] == "baseline"
                        and int(r["count"]) == k
                        and int(r["snr"]) == s
                    )
                    for s in snr
                ]
                for k in range(1, 5)
            ]
            labels = ["M1", "M2", "M3", "M4"]
            title = "Any coordinate  /  fits by supplied count"
        else:
            labels = ["LLS", "sub-DLA", "DLA"]
            data = [
                [
                    next(
                        (int(r["warn_logN"]), int(r["components"]))
                        for r in classes
                        if r["injected_class"] == kind and int(r["snr"]) == s
                    )
                    for s in snr
                ]
                for kind in labels
            ]
            title = "Log N only  /  components by injected class"
        a, b = np.moveaxis(np.array(data), -1, 0)
        ax.imshow(a / b, vmin=0, vmax=1, cmap=CM, aspect="auto")
        for y, x in np.ndindex(a.shape):
            ax.text(
                x,
                y,
                f"{a[y, x]}/{b[y, x]}",
                ha="center",
                va="center",
                color="white" if a[y, x] / b[y, x] > 0.48 else INK,
                fontsize=10,
                weight="bold",
            )
        ax.set(
            yticks=np.arange(len(labels)),
            yticklabels=labels,
            xticks=np.arange(5),
            xticklabels=snr,
            xlabel="S/N",
        )
        ax.set_title(title, loc="left")
    fig.text(
        0.034,
        0.104,
        "Each column reuses the same 128 sightlines and 320 components. "
        "Darker cells indicate larger warning fractions.",
        color=GREY,
    )
    fig.text(
        0.034,
        0.051,
        "These warnings cannot estimate the frequency of Gate R failure. "
        "Only one selected M2 view went through Gate R.",
        color=GREY,
    )
    fig.savefig(out / "population.png", dpi=145)
    plt.close(fig)


def evidence(state, report, out):
    fig = plt.figure(figsize=(11.5, 8.1))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.10,
        right=0.96,
        bottom=0.15,
        top=0.81,
        hspace=0.51,
        wspace=0.33,
        height_ratios=[0.93, 1],
    )
    ax = fig.add_subplot(grid[0, :])
    bridge = fig.add_subplot(grid[1, 0])
    ridge = fig.add_subplot(grid[1, 1])
    frame(
        fig,
        "What do the saved nodes actually resolve?",
        "Region A and B are reporting intervals. Neither layout passed the "
        "reference test.",
        "No smoothing or new scores. The lower panels use the same physical "
        "bins in both grids. Empty bins carry no information about the score.",
    )
    ax.set_title(
        "Red absorber     /     Full redshift window, 0.00025 bins", loc="left"
    )
    ax.set_yscale("log")
    ax.set(
        xlim=(3.235, 3.27),
        ylim=(1e-7, 2.1),
        ylabel="Scaled mass per bin",
        xlabel="Red redshift",
    )
    ax.axvline(3.25, color=GREY, ls="--", lw=0.9)
    ax.text(3.24965, 0.15, "A", ha="right", weight="bold")
    ax.text(3.25035, 0.15, "B", ha="left", weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, lw=0.65)
    for layout, color in enumerate(COLORS, 1):
        row = next(
            r for r in state["rows"] if r["layout"] == layout and r["percent"] == 100
        )
        peak = next(
            q for q in row["peaks"] if q["width"] == 0.00025 and q["readout"] == "node"
        )
        y = np.array(peak["masses"]) * np.exp(row["log_mass"] + OFFSET)
        ax.stairs(
            np.maximum(y, 1e-9),
            peak["edges"],
            color=color,
            label=f"Layout {layout}",
            lw=1.65,
            ls="-" if layout == 1 else "--",
            baseline=None,
        )
        r = next(
            r for r in report["records"] if r["layout"] == layout and "bridge" in r
        )
        band = r["red_band"]
        qs = np.array([b["z2_quantiles"] for b in band])
        xx = np.array([np.mean(b["h2_bin"]) for b in band])
        ridge.errorbar(
            xx + (-0.018 if layout == 1 else 0.018),
            qs[:, 1],
            yerr=[qs[:, 1] - qs[:, 0], qs[:, 2] - qs[:, 1]],
            fmt="o" if layout == 1 else "s",
            ms=5,
            capsize=3,
            lw=1.5,
            color=color,
        )
        pos = [np.mean(b["z1_bin"]) for b in r["bridge"]]
        vals = [b.get("best_score", np.nan) for b in r["bridge"]]
        bridge.plot(
            pos,
            vals,
            "o",
            color=color,
            ms=9 if layout == 1 else 4,
            markerfacecolor="none" if layout == 1 else color,
            markeredgewidth=1.7,
        )
    ax.legend(frameon=False, loc="upper right")
    bridge.axvspan(3.22090, 3.221, color="#ffe5c6", alpha=0.6)
    bridge.axvline(3.221, ls=":", lw=1, color=INK)
    bridge.text(
        3.22095, -451.87, "No L1\nnodes", ha="center", va="top", color=GREY, fontsize=9
    )
    bridge.set_title("B    /    Scores across the blue grid face", loc="left")
    bridge.set(
        xlim=(3.2209, 3.2212),
        ylim=(-452.77, -451.7),
        xlabel="Blue redshift",
        ylabel="Best sampled log score",
    )
    bridge.set_xticks([3.2209, 3.221, 3.2211, 3.2212])
    ridge.set_title("B    /    Redshift depends on log column", loc="left")
    ridge.set(
        xlabel="Red log N (dex), 0.2-wide bins", ylabel="Red redshift, Q16 to Q84"
    )
    ridge.set_xticks(xx)
    for p in (bridge, ridge):
        p.grid(axis="y", color=LIGHT, lw=0.65)
        p.set_axisbelow(True)
    fig.savefig(out / "evidence.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=True, parents=True)
    state = json.loads((root / "summary.json").read_text())
    info = json.loads((HERE / "geometry.json").read_text())
    geometry(root, state, out)
    mass_figure(root, state, info, out)
    context(out)
    evidence(state, info, out)
