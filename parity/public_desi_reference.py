"""Generate independent golden results with the pinned upstream DESI-GP pipeline."""

import copy
import json
from pathlib import Path

import numpy as np
from parity.likelihood_tolerances import SAMPLE_LOG_LIKELIHOOD_ATOL, SELECTION_CUTS
from parity.test_desi_filter_catalogue import run_reference
from pytest import MonkeyPatch
from tools.build_prior_table import read_lya_catalogue

from gp_dla_finder.catalogue import LEGACY_ABSORBER_COLUMNS


def prior_inputs(cache, out=None):
    los, ids, redshifts, columns = read_lya_catalogue(cache / "BOSSLyaDR9_cat.txt")
    out = cache if out is None else out
    los_file, dla_file = out / "los_catalog", out / "dla_catalog"
    np.savetxt(los_file, los, fmt="%d")
    np.savetxt(
        dla_file,
        np.column_stack((ids, redshifts, columns)),
        fmt=["%d", "%.17g", "%.17g"],
    )
    return cache / "catalog.mat", los_file, dla_file


def snapshot_work(directory, gp, draws):
    # The reference GP's mean multiplied by T gives T itself for a unit mean.
    # All fitted arrays and archived scores come from the unmodified upstream fit.
    unit_mean = copy.copy(gp)
    unit_mean.this_mu = np.ones_like(gp.this_mu)
    sample_z = gp.dla_samples.sample_z_dlas(gp.this_wavelengths, gp.z_qso)
    work = dict(
        flux=gp.y,
        noise_variance=gp.v,
        mean=gp.this_mu,
        factor=gp.this_M,
        absorption_variance=gp.this_omega2,
    )
    passes = []
    for column, scores in enumerate(gp.sample_log_likelihoods.T):
        valid = np.flatnonzero(np.isfinite(scores))
        if not valid.size:
            continue
        # Include the maximum and sparse work across the scan, including its tail.
        slots = np.unique(
            np.r_[
                np.nanargmax(scores),
                valid[np.linspace(0, len(valid) - 1, min(9, len(valid)), dtype=int)],
            ]
        )
        tuples = np.vstack((slots, gp.base_sample_inds[:column, slots])).T
        profiles, raw = [], []
        for indices in tuples:
            z, nhi = sample_z[indices], gp.dla_samples.nhi_samples[indices]
            profiles.append(unit_mean.this_dla_gp(z, nhi)[0])
            raw.append(gp.sample_log_likelihood_k_dlas(z, nhi))
        np.testing.assert_allclose(
            np.array(raw) - np.log(len(scores)),
            scores[slots],
            atol=SAMPLE_LOG_LIKELIHOOD_ATOL,
            rtol=0,
        )
        i = len(passes)
        work[f"tuples_{i}"], work[f"profiles_{i}"], work[f"scores_{i}"] = (
            tuples,
            profiles,
            raw,
        )
        passes.append(column + 1)
    for i, draw in enumerate(draws):
        work[f"draw_{i}"] = np.asarray(draw, dtype=np.int32)
    np.savez_compressed(directory / "work.npz", **work)
    return passes, len(draws)


def generate(directory, spec, targetid, sky, config, model, grid, priors, workers=2):
    """Only old GP outputs set the survey oracle. No new Finder runs here."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    traces = []

    def capture(gp, draws):
        traces.append(snapshot_work(directory, gp, draws))

    with MonkeyPatch.context() as patches:
        result, rows = run_reference(
            directory,
            patches,
            spec,
            config,
            model,
            grid,
            targetid=targetid,
            coordinates=sky,
            prior_files=priors,
            workers=workers,
            snapshot=capture,
        )
    if len(traces) != 1:
        raise ValueError(f"upstream did not complete TARGETID {targetid}")
    indices, final = reference_output(result, rows, targetid, config, directory)
    passes, n_draws = traces[0]
    gold = {
        "passes": passes,
        "draws": n_draws,
        "winning_tuple": indices,
        "final": final,
    }
    (directory / "gold.json").write_text(
        json.dumps(gold, indent=2, allow_nan=False) + "\n"
    )
    return gold


def reference_output(result, rows, targetid, config, directory):
    """Extract the old GP's decisions and write its native catalogue."""
    if int(result["target_ids"][0]) != targetid:
        raise ValueError(f"upstream did not complete TARGETID {targetid}")
    evidence = np.r_[
        result["log_likelihoods_no_dla"][0], result["log_likelihoods_dla"][0]
    ]
    posterior = result["model_posteriors"][0]
    selected = int(np.nanargmax(posterior))
    indices = []
    if selected:
        best = int(
            np.nanargmax(result["sample_log_likelihoods_dla"][0, :, selected - 1])
        )
        indices = [best, *map(int, result["base_sample_inds"][0, : selected - 1, best])]
    p = float(result["p_dlas"][0])
    candidates = [
        [selected, float(z), float(n)]
        for z, n in zip(
            result["MAP_z_dlas"][0, :selected],
            result["MAP_log_nhis"][0, :selected],
            strict=True,
        )
    ]
    if len(rows) != selected:
        raise ValueError(
            f"upstream selected {selected} absorbers and wrote {len(rows)} rows"
        )
    if len(rows):
        rows.write(directory / "upstream-dlacat.fits")
    # Its writer returns an empty tuple for M0. Use the pinned DESI column order there.
    names = rows.colnames if len(rows) else LEGACY_ABSORBER_COLUMNS
    columns = {name: list(rows[name].tolist()) if len(rows) else [] for name in names}
    for name, values in columns.items():
        columns[name] = [
            None if isinstance(v, float) and not np.isfinite(v) else v for v in values
        ]
    prefix = max(config.num_samples // 20, config.filter_n_initial_floor)
    final = {
        "discrete": {
            "targetid": targetid,
            "status": "completed",
            "mode": "filter",
            "selected": selected,
            "evaluated": np.isfinite(evidence).tolist(),
            "screening_n": prefix,
            "n_evaluated": prefix,
            "candidates": candidates,
            "detections": [p >= threshold for threshold in SELECTION_CUTS],
        },
        "log_evidence": [float(x) if np.isfinite(x) else None for x in evidence],
        "screening_score": float(evidence[1] - evidence[0]),
        "posterior": [
            float(prob) if np.isfinite(z) else None
            for z, prob in zip(evidence, posterior, strict=True)
        ],
        "p_absorber": p,
        "columns": columns,
    }
    return indices, final
