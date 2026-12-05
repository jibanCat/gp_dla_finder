"""Paired column-density fits for joint vs per-absorber instrumental broadening.

Usage: python tools/measure_multi_column_shifts.py OUTPUT [--draws 24].
Unit incident continuum, three Lyman lines plus optional bound-free opacity,
native log10 pixels, constant Gaussian errors. No GP marginalisation or prior
is used here; compare_multi_sightlines.py exercises the actual blind Finder.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from gp_dla_finder import multi_absorber_transmission, voigt_absorption
from gp_dla_finder.config import LYA_WAVELENGTH, LYB_WAVELENGTH
from gp_dla_finder.lls import LLS_EDGE_ANGSTROM
from gp_dla_finder.voigt import BOSS_KERNEL, PRODUCTION_KERNEL, lsf_kernel

Z_HIGH = 3.68
PIXEL_DEX = 1e-4
NOISE = 0.025


# Offset is expressed as a fraction of one detector pixel in log wavelength.
def aligned_z(rest, offset=0):
    return rest * (1 + Z_HIGH) / LYA_WAVELENGTH * 10 ** (offset * PIXEL_DEX) - 1


CASES = (
    ("separated LLS", 3.24, (17.65, 17.85), True),
    (
        "aligned Ly-alpha / Ly-beta",
        aligned_z(LYB_WAVELENGTH, 0.20),
        (18.0, 18.25),
        True,
    ),
    ("Ly-alpha / Lyman edge", aligned_z(LLS_EDGE_ANGSTROM, 0.35), (18.0, 17.65), True),
    ("aligned DLA wings", aligned_z(LYB_WAVELENGTH, 0.20), (20.30, 20.65), False),
)
WAVE = 10 ** (np.arange(35000, 37751) * PIXEL_DEX)  # 3162 to 5957 Angstrom
WAVE_OUT = WAVE[3:-3]


def fit(wave, zs, truth, flux, kernel, drop, order, free):
    def residual(params):
        redshifts = zs if not free else (1 + zs) * 10 ** (params[2:] * PIXEL_DEX) - 1
        profile = multi_absorber_transmission(
            wave,
            10 ** params[:2],
            redshifts,
            kernel=kernel,
            include_lyman_limit=drop,
            convolution=order,
        )
        return (profile - flux) / NOISE

    low, high = [16.0, 16.0], [22.5, 22.5]
    starts = [truth]
    if free:
        low += [-1.5, -1.5]
        high += [1.5, 1.5]
        # The sampled continuum has a jump at an edge pixel: probe both sides.
        starts = [np.r_[truth, a, b] for a, b in [(0, 0), (-0.45, 0.45), (0.45, -0.45)]]
    fits = [
        least_squares(
            residual,
            start,
            bounds=(low, high),
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-9,
            max_nfev=200,
        )
        for start in starts
    ]
    best = min((r for r in fits if r.success), key=lambda r: r.cost)
    return best.x, 2 * best.cost


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--draws", type=int, default=24)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(
        noise_sigma=NOISE,
        draws=args.draws,
        pixel_dex=PIXEL_DEX,
        wave_bounds=WAVE_OUT[[0, -1]].tolist(),
        z_high=Z_HIGH,
        order_of_components="ascending redshift",
        delta="joint - legacy",
        cases=[],
    )
    fig, axs = plt.subplots(len(CASES), 2, figsize=(11, 9), constrained_layout=True)
    for row, (label, lo, truth, drop) in enumerate(CASES):
        zs = np.array([lo, Z_HIGH])
        truth = np.array(truth)
        for kernel in (BOSS_KERNEL, PRODUCTION_KERNEL):
            weights = lsf_kernel(kernel)
            raw = [
                voigt_absorption(
                    WAVE, 10**n, z, include_lyman_limit=drop, broadening=False
                )
                for n, z in zip(truth, zs, strict=True)
            ]
            # Independent signal generator: explicit weighted detector windows.
            clean = (
                np.lib.stride_tricks.sliding_window_view(raw[0] * raw[1], len(weights))
                @ weights
            )
            separate = (
                np.lib.stride_tricks.sliding_window_view(raw[0], len(weights)) @ weights
            ) * (
                np.lib.stride_tricks.sliding_window_view(raw[1], len(weights)) @ weights
            )
            for order, oracle in (("legacy", separate), ("joint", clean)):
                actual = multi_absorber_transmission(
                    WAVE,
                    10**truth,
                    zs,
                    kernel=kernel,
                    include_lyman_limit=drop,
                    convolution=order,
                )
                np.testing.assert_allclose(actual, oracle, rtol=0, atol=1e-13)
            rec = dict(
                case=label,
                z=zs.tolist(),
                input_logN=truth.tolist(),
                drop=drop,
                kernel=kernel,
                max_abs_delta_T=float(np.max(np.abs(clean - separate))),
                draws=[],
            )
            for k in range(args.draws + 1):
                flux = clean.copy()
                if k:
                    flux += NOISE * np.random.default_rng(648600 + k).normal(
                        size=flux.size
                    )
                free = (
                    not k
                )  # repeat the fixed-z comparison in noise; profile z on noiseless flux
                record = {"seed": 648600 + k if k else None}
                for free_z in [False, True] if free else [False]:
                    key = "free_z" if free_z else "fixed_z"
                    fit_joint, chi_joint = fit(
                        WAVE, zs, truth, flux, kernel, drop, "joint", free_z
                    )
                    fit_old, chi_old = fit(
                        WAVE, zs, truth, flux, kernel, drop, "legacy", free_z
                    )
                    record[key] = dict(
                        joint=fit_joint.tolist(),
                        legacy=fit_old.tolist(),
                        delta=(fit_joint - fit_old).tolist(),
                        chi2_joint=chi_joint,
                        chi2_legacy=chi_old,
                    )
                rec["draws"].append(record)
            sample = np.array([r["fixed_z"]["delta"] for r in rec["draws"][1:]])
            rec["delta_logN_noise_q16_50_84"] = np.quantile(
                sample, [0.16, 0.5, 0.84], axis=0
            ).tolist()
            report["cases"].append(rec)
            print(
                label,
                kernel,
                rec["max_abs_delta_T"],
                rec["delta_logN_noise_q16_50_84"][1],
                flush=True,
            )
            if kernel == BOSS_KERNEL:
                i = np.argmax(np.abs(clean - separate))
                width = np.abs(WAVE_OUT - WAVE_OUT[i]) < 13
                ax, bx = axs[row]
                ax.plot(WAVE_OUT[width], clean[width], "o-", ms=3, label="Joint LSF")
                ax.plot(
                    WAVE_OUT[width],
                    separate[width],
                    "--",
                    color="tab:orange",
                    label="Legacy",
                )
                ax.set(ylabel="Transmission", title=label, ylim=(-0.05, 1.06))
                ax.ticklabel_format(style="plain", useOffset=False, axis="x")
                bx.axvline(0, color=".65", lw=1)
                for col, y, color in [(0, 1, "tab:blue"), (1, 0, "tab:orange")]:
                    q = np.asarray(rec["delta_logN_noise_q16_50_84"])[:, col]
                    bx.errorbar(
                        [q[1]],
                        [y],
                        xerr=[[q[1] - q[0]], [q[2] - q[1]]],
                        fmt="o",
                        color=color,
                    )
                bx.set(
                    yticks=[0, 1], yticklabels=["higher z", "lower z"], ylim=(-0.7, 1.7)
                )
                bx.ticklabel_format(
                    style="sci", scilimits=(-2, 2), axis="x", useOffset=False
                )
                if row == 0:
                    ax.legend(fontsize=8)
                    bx.set_title("Paired fixed-redshift fits (16th–84th percentile)")
    axs[-1, 0].set_xlabel("Observed wavelength (Å), near maximum profile difference")
    axs[-1, 1].set_xlabel("Change in log₁₀ N (joint − legacy), dex")
    fig.suptitle("Two H I absorbers on native BOSS pixels • 3 Lyman lines • S/N = 40")
    fig.savefig(args.output / "m2-column-shifts.png", dpi=160)
    (args.output / "m2-column-shifts.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
