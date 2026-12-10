"""Draw the review figures from measurements and the verified DR1 fixture."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
from parity.public_desi import (
    FIXTURE,
    read_manifest,
    read_spectrum,
    sha256,
    verify_file,
)
from parity.reports.dr1_cpu.measure import MODES

from gp_dla_finder import load_model
from gp_dla_finder.config import LYA_WAVELENGTH
from gp_dla_finder.gp.spectrum import prepare_spectrum

HERE = Path(__file__).resolve().parent
LABEL = {
    "upstream": "Upstream DESI-GP",
    "scalar": "Finder scalar",
    "torch-cpu": "Torch CPU FP64",
}
COLOR = {"upstream": "#966015", "scalar": "#2f64a3", "torch-cpu": "#08766b"}
MARKER = {"upstream": "^", "scalar": "s", "torch-cpu": "o"}
INK, GRAY, GRID = "#1e3443", "#536574", "#d5dee4"
EXAMPLES = (39627616906380652, 39627586921302395, 39627610912723000, 39627563030546926)


def title(fig, heading, subheading):
    fig.text(
        0.075,
        0.973,
        heading,
        ha="left",
        va="top",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(0.075, 0.918, subheading, ha="left", va="top", fontsize=10.7, color=GRAY)


def style_axis(ax, direction="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#a5b3bd")
    ax.tick_params(colors=GRAY, length=3)


def binned_flux(wave, flux, noise):
    edges = np.arange(910.0, 1252.1, 2.0)
    weights = 1.0 / noise
    total = np.histogram(wave, bins=edges, weights=weights)[0]
    values = np.histogram(wave, bins=edges, weights=weights * flux)[0]
    mean = np.divide(values, total, out=np.full_like(values, np.nan), where=total > 0)
    return (edges[:-1] + edges[1:]) / 2, mean


def spectrum_figure(data, out):
    manifest, config = read_manifest()
    if data["manifest_sha256"] != sha256(FIXTURE / "manifest.json"):
        raise ValueError("the figure inputs and frozen manifest differ")
    model = load_model(manifest["model"])
    targets = {t["targetid"]: t for t in manifest["targets"]}
    fig, axes = plt.subplots(4, 2, figsize=(11, 9.4), width_ratios=(1.55, 1))
    fig.subplots_adjust(
        left=0.08, right=0.985, top=0.82, bottom=0.10, wspace=0.15, hspace=0.62
    )
    title(
        fig,
        "Absorber detection on individual DESI spectra",
        "Three threshold cases and one four-absorber sightline from the DR1 replay",
    )
    handles = [
        Line2D([], [], color="#5b7287", lw=1.3, label="Observed flux (2 Å bins)"),
        Line2D(
            [],
            [],
            color=COLOR["torch-cpu"],
            lw=2.0,
            label="Upstream model mean at the winning tuple",
        ),
        Line2D(
            [],
            [],
            color=COLOR["upstream"],
            ls=":",
            lw=1.9,
            label="Catalogue Lyα centre",
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="center left",
        bbox_to_anchor=(0.070, 0.867),
        frameon=False,
        handlelength=2.2,
        columnspacing=1.6,
        fontsize=10,
    )
    for row, tid in enumerate(EXAMPLES):
        flux_ax, table = axes[row]
        target = targets[tid]
        per_mode = data["spectra"][str(tid)]
        meas = per_mode["upstream"]["decision"]
        path = FIXTURE / str(tid)
        for filename in ("gold.json", "work.npz"):
            verify_file(path / filename, target["gold_sha256"][filename])
        gold = json.loads((path / "gold.json").read_text())
        spec = prepare_spectrum(read_spectrum(target), model, config)
        with np.load(path / "work.npz", allow_pickle=False) as work:
            np.testing.assert_allclose(spec.flux, work["flux"], atol=1e-12, rtol=1e-12)
            wave = spec.rest_wavelength
            shown = work["mean"].copy()
            winner = meas["selected_model"]
            if winner:
                rung = gold["passes"].index(winner)
                matches = np.flatnonzero(
                    np.all(work[f"tuples_{rung}"] == gold["winning_tuple"], axis=1)
                )
                if len(matches) != 1:
                    raise ValueError(
                        f"missing unique upstream winning profile for {tid}"
                    )
                shown *= work[f"profiles_{rung}"][matches[0]]
            x, flux = binned_flux(wave, work["flux"], work["noise_variance"])
        flux_ax.plot(x, flux, color="#5b7287", lw=1.05)
        # Break the displayed model at large masked gaps.
        split = np.flatnonzero(np.diff(wave) > 2.0) + 1
        for indices in np.split(np.arange(len(wave)), split):
            flux_ax.plot(
                wave[indices], shown[indices], color=COLOR["torch-cpu"], lw=1.6
            )
        for z in meas["catalogue_z_dla"]:
            center = LYA_WAVELENGTH * (1 + z) / (1 + target["z_qso"])
            flux_ax.axvline(center, color=COLOR["upstream"], ls=":", lw=1.6)
        flux_ax.set_title(
            f"TARGETID {tid}     QSO z = {target['z_qso']:.3f}     M{winner}",
            loc="left",
            fontsize=10.4,
            color=INK,
            pad=5,
            weight="bold",
        )
        flux_ax.set_xlim(910, 1252)
        flux_ax.set_xticks([950, 1050, 1150, 1250])
        flux_ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        if row == len(EXAMPLES) - 1:
            flux_ax.set_xlabel("Quasar rest-frame wavelength (Å)")
        else:
            flux_ax.tick_params(labelbottom=False)
        style_axis(flux_ax)
        table.set_xlim(0, 1)
        table.set_ylim(0, 1)
        table.axis("off")
        cols = (0.005, 0.417, 0.636, 0.80, 0.957)
        cut_labels = [f"≥{cut:.2f}" for cut in data["detection_thresholds"]]
        for j, label in enumerate(["Mode", "P(abs.)", *cut_labels]):
            table.text(
                cols[j],
                0.99,
                label,
                ha="left" if j == 0 else "center",
                va="top",
                fontsize=9.5,
                color=GRAY,
                weight="bold",
            )
        table.axhline(0.78, color=GRID, lw=0.8)
        for j, mode in enumerate(MODES):
            decision = per_mode[mode]["decision"]
            y = 0.63 - 0.25 * j
            table.text(
                cols[0],
                y,
                ("Upstream", "Scalar", "Torch CPU")[j],
                fontsize=10.3,
                va="center",
                color=INK,
            )
            table.text(
                cols[1],
                y,
                f"{decision['p_absorber']:.5f}",
                ha="center",
                va="center",
                fontsize=10.1,
                color=INK,
            )
            for k, detected in enumerate(decision["detections"], start=2):
                table.text(
                    cols[k],
                    y,
                    "yes" if detected else "no",
                    ha="center",
                    va="center",
                    fontsize=10.2,
                    color="#096b62" if detected else GRAY,
                    weight="bold" if detected else "normal",
                )
    fig.text(
        0.019, 0.46, "Normalized flux", rotation=90, va="center", fontsize=11, color=INK
    )
    fig.text(
        0.08,
        0.022,
        "Decisions use full-precision posteriors. "
        "The plots show the original unmasked likelihood pixels.",
        fontsize=9.3,
        color=GRAY,
    )
    fig.savefig(out / "spectrum-detections.png", dpi=160, facecolor="white")
    plt.close(fig)


def scaling_figure(data, out):
    fig, (throughput, speedup) = plt.subplots(1, 2, figsize=(10.8, 5.85))
    fig.subplots_adjust(left=0.089, right=0.984, top=0.742, bottom=0.20, wspace=0.34)
    title(
        fig,
        f"Worker scaling on {data['host_label']}",
        "Two unprofiled trials per point  ·  16 completed spectra per trial  ·  "
        "one BLAS thread per worker",
    )
    workers = np.array(sorted({row["workers"] for row in data["timings"]}))
    for mode in MODES:
        rates, totals, times = [], [], []
        for w in workers:
            trials = sorted(
                (r for r in data["timings"] if r["mode"] == mode and r["workers"] == w),
                key=lambda r: r["trial"],
            )
            duration = np.array([r["seconds"] for r in trials])
            count = np.array([r["completed"] for r in trials])
            rates.append(count * 3600 / duration)
            totals.append(count.sum())
            times.append(duration)
        times, rates = np.array(times), np.array(rates)
        pooled = 3600 * np.asarray(totals) / times.sum(axis=1)
        ratios = rates / rates[0]
        for ax, value, trial_vals in (
            (throughput, pooled, rates),
            (speedup, pooled / pooled[0], ratios),
        ):
            low, high = trial_vals.min(axis=1), trial_vals.max(axis=1)
            errors = np.maximum(0, [value - low, high - value])
            ax.errorbar(
                workers,
                value,
                yerr=errors,
                fmt=MARKER[mode] + "-",
                lw=2,
                markersize=6,
                capsize=4,
                elinewidth=1.1,
                color=COLOR[mode],
                label=LABEL[mode],
            )
    speedup.plot(workers, workers, "--", color="#8a969f", lw=1.1, zorder=0)
    speedup.annotate(
        "linear",
        (7.8, 7.8),
        xytext=(-4, -12),
        textcoords="offset points",
        ha="right",
        color=GRAY,
        fontsize=9,
    )
    throughput.set_ylabel("Completed spectra per host-hour")
    speedup.set_ylabel("Speedup over one worker in the same mode")
    throughput.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    speedup.set_ylim(bottom=0, top=max(8.5, speedup.get_ylim()[1]))
    throughput.set_ylim(bottom=0)
    for ax in (throughput, speedup):
        ax.set_xscale("log", base=2)
        ax.set_xticks(workers, labels=workers)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(0.90, 8.9)
        ax.set_xlabel("Worker processes")
        style_axis(ax)
    handles, labels = throughput.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.065, 0.835),
        frameon=False,
        ncol=3,
        fontsize=10.5,
        columnspacing=2.2,
    )
    fig.text(
        0.089,
        0.042,
        "Points pool both trials. Whiskers span the two observations. "
        "Upstream parallelizes samples within a spectrum.\n"
        "Both Finder modes distribute complete spectra across workers.",
        fontsize=9.4,
        color=GRAY,
    )
    fig.savefig(out / "worker-scaling.png", dpi=160, facecolor="white")
    plt.close(fig)


def stage_figure(data, out):
    keys = ("one_absorber_log_evidence", "_refine_filter_scan", "multi_absorber_rungs")
    fig, ax = plt.subplots(figsize=(9.1, 4.6))
    fig.subplots_adjust(left=0.215, right=0.94, bottom=0.19, top=0.72)
    title(
        fig,
        "Time spent in the FILTER ladder",
        "Inclusive wall time for eight blind DR1 spectra with a single worker",
    )
    y = np.arange(3)[::-1]
    for mode, offset in (("scalar", 0.17), ("torch-cpu", -0.17)):
        seconds = [data["stages"][mode][k]["nanoseconds"] / 1e9 for k in keys]
        bars = ax.barh(y + offset, seconds, 0.28, color=COLOR[mode], label=LABEL[mode])
        ax.bar_label(bars, fmt="%.2f s", padding=5, fontsize=10.1, color=INK)
    ax.set_yticks(y, labels=["M1 FILTER prefix", "M1 refinement", "M2–M4 rungs"])
    ax.set_xlim(0, ax.get_xlim()[1] * 1.14)
    ax.set_xlabel("Seconds for eight completed spectra")
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.02),
        frameon=False,
        ncol=2,
        fontsize=9.7,
    )
    style_axis(ax, "x")
    fig.savefig(out / "stage-profile.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "measurements.json")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    measured = json.loads(args.data.read_text())
    plt.rcParams.update(
        {"font.size": 10.5, "axes.labelcolor": INK, "font.family": "DejaVu Sans"}
    )
    spectrum_figure(measured, args.out)
    scaling_figure(measured, args.out)
    stage_figure(measured, args.out)
