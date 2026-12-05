"""Compare joint and legacy LSF fits on two DR16 Fumagalli Table 1 sightlines.

Run with the directory containing the two DR16 v5_13_0 spectra and an output
directory. Report both the winning multiplicity and the best pair conditional
on M2, even when the catalogue would select a different number of absorbers.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from tools.compare_lls_spectra import read_sightline

from gp_dla_finder import Config, load_model, multi_absorber_transmission
from gp_dla_finder.finder import Finder, results_to_catalogue
from gp_dla_finder.gp.evidence import (
    absorber_search_window,
    assemble_model,
    one_absorber_log_evidence,
)
from gp_dla_finder.gp.likelihood import log_mvnpdf_low_rank
from gp_dla_finder.gp.spectrum import prepare_spectrum
from gp_dla_finder.io.fits import write_catalogue
from gp_dla_finder.io.structured import write_structured_results
from gp_dla_finder.multi import seeded_resampler, two_absorber_log_evidence
from gp_dla_finder.voigt import BOSS_KERNEL

SIGHTLINES = (
    (
        "spec-6486-56328-0166",
        3.842,
        3.676,
        "7642fcdbaf3db6302b6c9bb750886b15219cfb04c6686ef4fa03ec27f34da325",
    ),
    (
        "spec-10228-58223-0374",
        3.757,
        None,
        "e29102f3f1e7592112f1efd30573238485175e35f39e43b5ab9046930a315cff",
    ),
)


def columns_at_fixed_redshifts(prepared, model, config, pair):
    """Bounded, local M2 likelihood fits. The GP is marginalized at every trial."""
    zs, logn = np.asarray(pair).T

    def profile(ns):
        return multi_absorber_transmission(
            prepared.padded_wavelength,
            10**ns,
            zs,
            num_lines=config.num_lines,
            kernel=config.lsf_kernel,
            include_lyman_limit=config.include_lyman_limit,
            backend=config.voigt_backend,
            convolution=config.resolved_multi_absorber_convolution,
        )[prepared.mask_in_window]

    def objective(ns):
        t = profile(ns)
        return -log_mvnpdf_low_rank(
            prepared.flux,
            model.mean * t,
            model.factor * t[:, None],
            model.absorption_variance * t**2 + prepared.noise_variance,
        )

    bounds = [config.log_nhi_range] * len(zs)
    starts = [
        logn,
        np.clip(logn + [0.2, -0.2], *config.log_nhi_range),
        np.clip(logn + [-0.2, 0.2], *config.log_nhi_range),
    ]
    fits = [
        minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(ftol=1e-14, gtol=1e-6, eps=1e-6, maxiter=200),
        )
        for start in starts
    ]
    successful = [r for r in fits if r.success]
    if not successful:
        raise RuntimeError("All conditional column-density fits failed")
    best = min(successful, key=lambda r: r.fun)
    return dict(
        grid_logL=float(-objective(logn)),
        optimized_logL=float(-best.fun),
        optimized_logN=best.x.tolist(),
        converged_starts=len(successful),
        spread_logL=max(r.fun for r in successful) - best.fun,
        bound_hit=bool(
            np.any(
                np.min(
                    np.abs(best.x[:, None] - np.asarray(config.log_nhi_range)[None, :]),
                    axis=1,
                )
                < 1e-4
            )
        ),
    )


def run_case(finder, spectrum, targetid):
    result = finder.run(spectrum, targetid=targetid)
    if not result.completed or result.n_evaluated != finder.grid.num_samples:
        raise RuntimeError(f"Finder failed on {targetid}: {result.reason}")
    cfg, ladder = finder.config, result.ladder
    assert ladder is not None and len(ladder.log_evidences) == 5
    best = sorted(
        (c.grid_z_abs, c.grid_log_nhi, c.lls_edge_coverage)
        for c in result.absorber_candidates
    )
    prepared = prepare_spectrum(spectrum, finder.model, cfg)
    tau = result.mean_flux.tau_0 if result.mean_flux else None
    model = assemble_model(prepared, finder.model, cfg, tau_0=tau)
    if ladder.selected_model == 2:
        pair = [v[:2] for v in best]
    else:
        _, scores = one_absorber_log_evidence(
            prepared, model, finder.grid, cfg, mode="exact", return_samples=True
        )
        logz, scores, partners = two_absorber_log_evidence(
            prepared,
            model,
            finder.grid,
            cfg,
            one_absorber_samples=scores,
            resampler=seeded_resampler(cfg.seed),
        )
        np.testing.assert_equal(logz, ladder.log_evidences[2])
        pair = []
        if np.isfinite(logz):
            zs = finder.grid.sample_redshifts(*absorber_search_window(prepared, cfg))
            index = int(np.nanargmax(scores))
            pair = sorted(
                (zs[i], np.log10(finder.grid.nhi_samples[i]))
                for i in [index, partners[index]]
            )
    return result, dict(
        logZ=[float(v) if np.isfinite(v) else None for v in ladder.log_evidences],
        posteriors=ladder.model_posteriors,
        selected=ladder.selected_model,
        log_priors=ladder.log_priors,
        best_selected=best,
        best_M2=pair,
        conditional_M2=columns_at_fixed_redshifts(prepared, model, cfg, pair)
        if pair
        else None,
        tau_0=tau,
        complete=ladder.complete,
        bracketed_M1=result.n_lls_edges_bracketed,
        grid_size=result.n_evaluated,
        pixels=result.n_usable_pixels,
        seed=cfg.seed,
        model=finder.model.name,
        grid=finder.grid.name,
        config_digest=cfg.digest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fiber", type=int, choices=[166, 374])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lls-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    model = load_model("eboss_dr16q_minus_dr12q")
    drop_settings = (True,) if args.lls_only else (True, False)
    for name, zq, zpaper, sha in SIGHTLINES:
        fiber = int(name.split("-")[-1])
        if args.fiber is not None and fiber != args.fiber:
            continue
        spectrum = read_sightline(args.inputs / f"{name}.fits", zq, sha)
        for drop in drop_settings:
            for order in ("legacy", "joint"):
                config = Config(
                    preset="eboss-multi-comparison",
                    max_absorbers=4,
                    experimental_multi_absorber=True,
                    filter_low_likelihood=False,
                    num_samples=10_000,
                    sample_grid="pw14_172_225_10000",
                    min_lambda=850.75,
                    max_lambda=1250,
                    num_lines=3,
                    seed=args.seed,
                    lsf_kernel=BOSS_KERNEL,
                    include_lyman_limit=drop,
                    multi_absorber_convolution=order,
                )
                result, record = run_case(Finder(config, model=model), spectrum, fiber)
                record.update(
                    input_sha256=sha,
                    z_qso=zq,
                    catalogue_z_lls=zpaper,
                    lls=drop,
                    order=order,
                    name=name,
                )
                tag = f"-seed{args.seed}" if args.seed else ""
                stem = args.output / f"{name}-edge{int(drop)}-{order}{tag}"
                stem.with_suffix(".json").write_text(
                    json.dumps(record, indent=2, allow_nan=False)
                )
                cat = results_to_catalogue([result], detection_threshold=0.98)
                write_catalogue(str(stem) + ".fits", cat)
                write_structured_results(str(stem) + "-catalogue.json", cat)
                print(name, drop, order, record["selected"], record["logZ"], flush=True)


if __name__ == "__main__":
    main()
