"""Two independent likelihood checks. Only the validation harness observes the RNG."""

import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from gp_dla_finder import multi
from gp_dla_finder.finder import results_to_catalogue
from gp_dla_finder.gp import evidence
from gp_dla_finder.gp.likelihood import log_mvnpdf_low_rank
from gp_dla_finder.io.fits import write_legacy_catalogue

from .likelihood_tolerances import (
    CATALOGUE_ATOL,
    LOG_EVIDENCE_ATOL,
    POSTERIOR_ATOL,
    POSTERIOR_RTOL,
    SAMPLE_LOG_LIKELIHOOD_ATOL,
    SELECTION_CUTS,
    WIDTH_ATOL,
    WIDTH_RTOL,
)


@contextmanager
def record_draws():
    """Observe the real seeded resampler without changing any weights or draws."""
    draws = []
    original = multi.seeded_resampler

    def factory(seed):
        resample = original(seed)

        def observe(weights, size):
            indices = resample(weights, size)
            draws.append(indices.copy())
            return indices

        return observe

    with patch.object(multi, "seeded_resampler", factory):
        yield draws


def first_divergence(reference, actual):
    for rung, (left, right) in enumerate(zip(reference, actual, strict=False), 2):
        common = min(len(left), len(right))
        different = np.flatnonzero(left[:common] != right[:common])
        if different.size:
            i = int(different[0])
            return {
                "rung": rung,
                "draw": i,
                "reference": int(left[i]),
                "actual": int(right[i]),
            }
        if len(left) != len(right):
            return {
                "rung": rung,
                "draw": common,
                "draw_counts": [len(left), len(right)],
            }
    if len(reference) != len(actual):
        return {
            "rung": 2 + min(len(reference), len(actual)),
            "draw": 0,
            "rung_counts": [len(reference), len(actual)],
        }
    return None


def final_science(result, sky, fits_path):
    """Read the actual DESI writer output; preserve row and candidate ordering."""
    catalogue = results_to_catalogue(
        [result], detection_threshold=0.0, sky_coordinates={result.targetid: sky}
    )
    write_legacy_catalogue(fits_path, catalogue)
    with fits.open(fits_path) as hdus:
        table = hdus[1].data
        columns = {name: table[name].tolist() for name in table.names}
    ladder = result.ladder

    def finite_or_none(value):
        return float(value) if np.isfinite(value) else None

    return {
        "discrete": {
            "targetid": result.targetid,
            "status": result.status,
            "reason": result.reason,
            "mode": result.evidence_mode,
            "n_evaluated": result.n_evaluated,
            "screening_n": result.screening_n_evaluated,
            "selected": ladder.selected_model if ladder else None,
            "evaluated": [bool(np.isfinite(z)) for z in ladder.log_evidences]
            if ladder
            else [],
            "candidates": [
                [c.model, c.grid_z_abs, c.grid_log_nhi]
                for c in result.absorber_candidates
            ],
            "detections": [bool(result.detected(cut)) for cut in SELECTION_CUTS],
        },
        "log_evidence": [finite_or_none(v) for v in ladder.log_evidences]
        if ladder
        else [],
        "screening_score": finite_or_none(result.screening_score),
        "posterior": [
            finite_or_none(p) if np.isfinite(z) else None
            for p, z in zip(ladder.model_posteriors, ladder.log_evidences, strict=True)
        ]
        if ladder
        else [],
        "p_absorber": finite_or_none(result.p_absorber),
        "columns": columns,
    }


def freeze_control(finder, spectrum, targetid, sky, directory):
    """Scalar golden data for the three generated controls only."""
    fixed = {}
    passes = []
    orig = evidence._score_profiles
    with record_draws() as draws:

        def capture(p, model, config, indices, profile_at, scores, shift):
            orig(p, model, config, indices, profile_at, scores, shift)
            if not len(indices):
                return
            if not fixed:
                fixed.update(
                    flux=p.flux,
                    noise_variance=p.noise_variance,
                    mean=model.mean,
                    factor=model.factor,
                    absorption_variance=model.absorption_variance,
                )
            # Exercise sparse indices and an incomplete 128-row batch without saving
            # the whole 50k-by-pixel slab. These rows are identical on every device.
            slots = np.asarray(indices)[
                np.linspace(0, len(indices) - 1, min(129, len(indices)), dtype=int)
            ]
            profiles = np.stack([profile_at(i) for i in slots])
            raw = np.array(
                [
                    log_mvnpdf_low_rank(
                        p.flux,
                        model.mean * a,
                        model.factor * a[:, None],
                        model.absorption_variance * a**2 + p.noise_variance,
                    )
                    for a in profiles
                ]
            )
            np.testing.assert_array_equal(raw - shift, scores[slots])
            index = len(passes)
            fixed[f"profiles_{index}"] = profiles
            fixed[f"scores_{index}"] = raw
            fixed[f"tuples_{index}"] = np.vstack([slots, *(d[slots] for d in draws)]).T
            passes.append(1 + len(draws))

        with patch.object(evidence, "_score_profiles", capture):
            result = finder.run(spectrum, targetid=targetid)
    for index, draw in enumerate(draws):
        fixed[f"draw_{index}"] = draw
    np.savez_compressed(directory / "work.npz", **fixed)
    summary = {
        "passes": passes,
        "draws": len(draws),
        "final": final_science(result, sky, directory / "scalar.fits"),
    }
    (directory / "gold.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )


def fixed_work_check(work, passes, config):
    if not passes:
        return {"profiles": 0, "max_abs_delta": None, "passed": False}
    p = SimpleNamespace(flux=work["flux"], noise_variance=work["noise_variance"])
    model = SimpleNamespace(
        **{k: work[k] for k in ("mean", "factor", "absorption_variance")}
    )
    if config.likelihood_backend == "torch":
        from gp_dla_finder.gp._torch_likelihood import prepare_profile_likelihood

        score = prepare_profile_likelihood(p, model, config.likelihood_device)
    else:

        def score(profiles):
            return np.array(
                [
                    log_mvnpdf_low_rank(
                        p.flux,
                        model.mean * a,
                        model.factor * a[:, None],
                        model.absorption_variance * a**2 + p.noise_variance,
                    )
                    for a in profiles
                ]
            )

    batch_size = config.likelihood_batch_size
    total, worst, passed = 0, 0.0, True
    for i, rung in enumerate(passes):
        profiles, expected = work[f"profiles_{i}"], work[f"scores_{i}"]
        assert work[f"tuples_{i}"].shape == (len(profiles), rung)
        actual = np.concatenate(
            [
                score(profiles[j : j + batch_size])
                for j in range(0, len(profiles), batch_size)
            ]
        )
        passed &= bool(
            np.allclose(
                actual,
                expected,
                atol=SAMPLE_LOG_LIKELIHOOD_ATOL,
                rtol=0,
                equal_nan=True,
            )
        )
        finite = np.isfinite(actual) & np.isfinite(expected)
        if finite.any():
            worst = max(worst, float(np.max(np.abs(actual[finite] - expected[finite]))))
        total += len(expected)
    return {"profiles": total, "max_abs_delta": worst, "passed": passed}


def compare_final(expected, actual):
    issues = []

    def check(name, left, right, atol, rtol=0.0):
        a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
        if a.shape != b.shape or not np.allclose(
            a, b, atol=atol, rtol=rtol, equal_nan=True
        ):
            issues.append(name)

    for key, value in expected["discrete"].items():
        if key == "candidates":
            # Physical coordinates can round differently when log10(NHI) is
            # reconstructed. Ordered grid indices are checked separately for the survey.
            check(key, value, actual["discrete"][key], CATALOGUE_ATOL)
        elif actual["discrete"][key] != value:
            issues.append(key)
    for key in ("log_evidence", "screening_score"):
        check(key, expected[key], actual[key], LOG_EVIDENCE_ATOL)
    for key in ("posterior", "p_absorber"):
        check(key, expected[key], actual[key], POSTERIOR_ATOL, POSTERIOR_RTOL)
    left, right = expected["columns"], actual["columns"]
    if list(left) != list(right):
        return [*issues, "FITS schema"]
    for col in left:
        if col in ("TARGETID", "DLAID", "DLAFLAG"):
            if left[col] != right[col]:
                issues.append(col)
        elif col in ("Z_DLA_ERR", "NHI_ERR"):
            check(col, left[col], right[col], WIDTH_ATOL, WIDTH_RTOL)
        elif col in ("LOGP_DLA", "LOGP_NULL"):
            check(col, left[col], right[col], LOG_EVIDENCE_ATOL)
        else:
            check(col, left[col], right[col], CATALOGUE_ATOL)
    return issues


def spectrum_decision(final):
    """Keep the measured per-spectrum decision and the catalogue's row order."""
    return {
        "p_absorber": final["p_absorber"],
        "selected_model": final["discrete"]["selected"],
        "detections": final["discrete"]["detections"],
        "catalogue_z_dla": final["columns"]["Z_DLA"],
    }


def check_sightline(finder, spectrum, targetid, sky, frozen, output_fits):
    gold = json.loads((frozen / "gold.json").read_text())
    config = finder.config
    with np.load(frozen / "work.npz", allow_pickle=False) as work:
        kernel = fixed_work_check(work, gold["passes"], config)
        # A fresh Finder.run is free to follow its own resampling trajectory.
        with record_draws() as draws:
            result = finder.run(spectrum, targetid=targetid)
        divergence = first_divergence(
            [work[f"draw_{i}"] for i in range(gold["draws"])], draws
        )
    actual = final_science(result, sky, output_fits)
    issues = compare_final(gold["final"], actual)
    if "winning_tuple" in gold and result.completed:
        from gp_dla_finder.gp.spectrum import prepare_spectrum

        prepared = prepare_spectrum(spectrum, finder.model, config)
        zs = finder.grid.sample_redshifts(
            *evidence.absorber_search_window(prepared, config)
        )
        actual_tuple = []
        for candidate in result.absorber_candidates:
            # Use the same scalar log10 as Finder when identifying an exact tuple.
            matches = [
                i
                for i in np.flatnonzero(zs == candidate.grid_z_abs)
                if float(np.log10(finder.grid.nhi_samples[i])) == candidate.grid_log_nhi
            ]
            actual_tuple.append(int(matches[0]) if len(matches) == 1 else None)
        if actual_tuple != gold["winning_tuple"]:
            issues.append("ordered winning grid tuple")
    deltas = {}
    for name in ("log_evidence", "posterior"):
        left, right = (
            np.asarray(values[name], dtype=float) for values in (gold["final"], actual)
        )
        if left.shape == right.shape:
            finite = np.isfinite(left) & np.isfinite(right)
            deltas[name] = (
                float(np.max(np.abs(left[finite] - right[finite])))
                if finite.any()
                else None
            )
    return {
        "targetid": targetid,
        "fixed_work": kernel,
        "end_to_end": {
            "spectrum": spectrum_decision(actual),
            "first_resampling_divergence": divergence,
            "max_abs_delta": deltas,
            "mismatches": issues,
            "passed": not issues,
        },
        "passed": bool(kernel["passed"] and not issues),
    }
