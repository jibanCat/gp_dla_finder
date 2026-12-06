"""Fit the positive and clear DR16 sightlines in Fumagalli et al. Table 1.

Supply a directory containing the two v5_13_0 SDSS lite FITS files. The fit
uses native pixels. Only the displayed flux and curves are binned.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from gp_dla_finder import Config, load_model, voigt_absorption
from gp_dla_finder.finder import Finder
from gp_dla_finder.gp.evidence import assemble_model
from gp_dla_finder.gp.spectrum import Spectrum, prepare_spectrum
from gp_dla_finder.lls import LLS_EDGE_ANGSTROM, LLS_PROFILE
from gp_dla_finder.voigt import BOSS_KERNEL

CASES = [
    (
        625,
        3.598,
        3.356,
        "1c62c5613825e9edc0cd597382afc5355c190354113f90f760ffa68ad5da9aaf",
    ),
    (
        374,
        3.757,
        None,
        "e29102f3f1e7592112f1efd30573238485175e35f39e43b5ab9046930a315cff",
    ),
]


def read_sightline(path, z_qso, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected DR16 FITS content in {path}")
    with fits.open(path) as hdus:
        coadd = hdus[1].data
        wave = 10.0 ** coadd["LOGLAM"].astype(float)
        flux = coadd["FLUX"].astype(float)
        ivar = coadd["IVAR"].astype(float)
        good_ivar = (ivar > 0) & np.isfinite(ivar)
        mask = (wave <= 3750) | (coadd["AND_MASK"] != 0) | ~np.isfinite(flux)
        return Spectrum(
            wavelength=wave,
            flux=flux,
            ivar=np.where(good_ivar, ivar, 0),
            mask=mask,
            z_qso=z_qso,
        )


def conditional_mean(prepared, assembled, profile):
    """Conditional mean of the shared low-rank spectrum given its native flux."""
    mean = profile * assembled.mean
    basis = profile[:, None] * assembled.factor
    variance = prepared.noise_variance + profile**2 * assembled.absorption_variance
    weighted = basis.T / variance
    coefficients = np.linalg.solve(
        np.eye(assembled.rank) + weighted @ basis, weighted @ (prepared.flux - mean)
    )
    return mean + basis @ coefficients


def fit_sightline(spectrum, z_paper, model, config):
    p = prepare_spectrum(spectrum, model, config)
    report = {"usable_pixels": p.n_pixels}
    curves = []
    for key, enabled in (("lines", False), ("lines_and_edge", True)):
        cfg = config.replace(include_lyman_limit=enabled)
        result = Finder(cfg, model=model).run(spectrum)
        if not result.completed or result.n_evaluated != cfg.num_samples:
            raise RuntimeError(f"{key} failed to evaluate the complete grid")
        (candidate,) = result.absorber_candidates
        z = candidate.grid_z_abs
        logn = candidate.grid_log_nhi
        assembled = assemble_model(p, model, cfg, tau_0=result.mean_flux.tau_0)
        if not curves:
            curves.append(conditional_mean(p, assembled, np.ones(p.n_pixels)))
        elif report["lines"]["lnZ_null"] != result.log_evidence_null:
            raise RuntimeError("The two comparisons have different null evidences")
        transmission = voigt_absorption(
            p.padded_wavelength,
            10**logn,
            z,
            num_lines=cfg.num_lines,
            kernel=cfg.lsf_kernel,
            include_lyman_limit=enabled,
        )[p.mask_in_window]
        curves.append(conditional_mean(p, assembled, transmission))
        report[key] = {
            "best_z": z,
            "best_log_nhi": logn,
            "lnZ_M1": result.log_evidence_absorber,
            "lnZ_null": result.log_evidence_null,
            "ln_BF_M1_over_null": result.log_bayes_factor,
            "coverage_at_best_z": candidate.lls_edge_coverage,
            "n_edges_bracketed": result.n_lls_edges_bracketed,
            "n_evaluated": result.n_evaluated,
            "fitted_tau_0": result.mean_flux.tau_0,
            "config_digest": cfg.digest,
        }
    report["delta_lnZ_edge_minus_lines"] = (
        report["lines_and_edge"]["lnZ_M1"] - report["lines"]["lnZ_M1"]
    )
    if z_paper is not None:
        edge = LLS_EDGE_ANGSTROM * (1 + z_paper)
        w = p.wavelength
        blue = w[w <= edge] / (1 + z_paper)
        report["at_paper_redshift"] = {
            "observed_edge_A": edge,
            "usable_blue_pixels": blue.size,
            "usable_blue_rest_range_A": [blue.min(), blue.max()],
            "usable_within_50A_blue": int(
                np.count_nonzero((w >= edge - 50) & (w <= edge))
            ),
            "usable_within_50A_red": int(
                np.count_nonzero((w > edge) & (w <= edge + 50))
            ),
        }
    return p, curves, report


def draw_sightline(axes, p, curves, fiber, z_paper, z_fit):
    # The same 8-A bins and inverse-variance weights apply to every series.
    edges = np.arange(3904, 4401, 8)
    w = p.wavelength
    weights = 1 / p.noise_variance
    sums = np.histogram(w, bins=edges, weights=weights)[0]
    used = sums > 0

    def bin_flux(flux):
        totals = np.histogram(w, bins=edges, weights=weights * flux)[0]
        return totals[used] / sums[used]

    x = ((edges[1:] + edges[:-1]) / 2)[used]
    data = bin_flux(p.flux)
    error = 1 / np.sqrt(sums[used])
    upper, lower = axes
    upper.errorbar(
        x,
        data,
        yerr=error,
        fmt="o",
        ms=3.2,
        color="#384047",
        alpha=0.8,
        elinewidth=0.7,
        label="DR16 flux ± 1σ",
    )
    for curve, label, color, style in zip(
        curves,
        ("No absorber", "Three lines", "Three lines + drop"),
        ("#777777", "#b45312", "#006c78"),
        (":", "--", "-"),
        strict=True,
    ):
        fitted = bin_flux(curve)
        upper.plot(x, fitted, color=color, ls=style, lw=1.8, label=label)
        lower.plot(x, (data - fitted) / error, color=color, ls=style, lw=1.2)
    lower.axhline(0, color="#333333", lw=0.7)
    label = (
        f"paper LLS at z = {z_paper}"
        if z_paper is not None
        else "paper clear sightline"
    )
    upper.set_title(f"10228–58223–{fiber:04d}\n{label}", fontsize=12)
    for ax in axes:
        ax.set_xlim(3904, 4400)
        if z_paper is not None:
            ax.axvline(
                LLS_EDGE_ANGSTROM * (1 + z_paper), ls="-.", color="#815886", lw=1
            )
            ax.axvline(LLS_EDGE_ANGSTROM * (1 + z_fit), color="#006c78", ls=":", lw=1)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    lower.set_xlabel("Observed wavelength (Å)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits_dir", type=Path)
    parser.add_argument("output_png", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    model = load_model("eboss_dr16q_minus_dr12q")
    cfg = Config(
        preset="eboss-lls-checkpoint",
        max_absorbers=1,
        num_samples=10_000,
        sample_grid="pw14_172_225_10000",
        min_lambda=850.75,
        max_lambda=1250,
        num_lines=3,
        lsf_kernel=BOSS_KERNEL,
    )
    report = {
        "paper_table": "https://arxiv.org/pdf/2009.03322#page=8",
        "sdss_run2d": "v5_13_0",
        "model": model.name,
        "grid": cfg.sample_grid,
        "rest_window_A": [cfg.min_lambda, cfg.max_lambda],
        "num_lines": cfg.num_lines,
        "lsf_kernel": cfg.lsf_kernel,
        "continuum_profile": LLS_PROFILE,
        "continuum_rest_edge_A": LLS_EDGE_ANGSTROM,
        "cases": {},
    }
    fig, axs = plt.subplots(
        2,
        2,
        sharex="col",
        figsize=(11, 5.7),
        height_ratios=(2.4, 1),
    )
    for column, (fiber, z_qso, z_paper, digest) in enumerate(CASES):
        name = f"spec-10228-58223-{fiber:04d}"
        spec = read_sightline(args.fits_dir / f"{name}.fits", z_qso, digest)
        p, curves, measured = fit_sightline(spec, z_paper, model, cfg)
        report["cases"][name] = {
            "input_sha256": digest,
            "z_qso": z_qso,
            "paper_z_lls": z_paper,
            **measured,
        }
        draw_sightline(
            axs[:, column],
            p,
            curves,
            fiber,
            z_paper,
            measured["lines_and_edge"]["best_z"],
        )
    axs[0, 0].set_ylabel("Normalized flux")
    axs[1, 0].set_ylabel("Residual / bin noise")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, frameon=False)
    fig.suptitle(
        "SDSS DR16 flux and conditional GP fits", fontsize=16, fontweight="bold"
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.99))
    fig.savefig(args.output_png, dpi=160)
    plt.close(fig)
    args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
