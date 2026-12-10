"""Generated controls for both parity contracts. Requires the torch extra."""

import json
import os
import shutil
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from parity.likelihood_checks import (
    check_sightline,
    compare_final,
    first_divergence,
    fixed_work_check,
    freeze_control,
)
from parity.test_desi_filter_catalogue import SKY, TARGETID, make_spectrum
from scipy.stats import multivariate_normal

from gp_dla_finder import Config
from gp_dla_finder.finder import Finder, results_to_catalogue
from gp_dla_finder.gp import evidence
from gp_dla_finder.io.fits import read_catalogue_metadata, write_catalogue


@pytest.mark.parametrize("rank", [0, 20, 30])
def test_torch_scores_sparse_profiles_against_dense_gaussian(rank):
    rng = np.random.default_rng(11)
    pixels = 40
    prepared = SimpleNamespace(
        flux=rng.normal(size=pixels), noise_variance=rng.uniform(0.2, 1, pixels)
    )
    model = SimpleNamespace(
        mean=rng.normal(size=pixels),
        factor=rng.normal(size=(pixels, rank)),
        absorption_variance=rng.uniform(0, 0.1, pixels),
    )
    profiles = rng.uniform(0, 1, (7, pixels))
    indices = [4, 1, 6]
    config = Config.desi_y3(
        likelihood_backend="torch",
        likelihood_batch_size=2,
        likelihood_device=os.environ.get("GPDLA_TEST_DEVICE", "cpu"),
    )
    shift = np.log(7)
    actual = np.full(len(profiles), np.nan)
    with patch.object(torch.linalg, "cholesky", wraps=torch.linalg.cholesky) as chol:
        evidence._score_profiles(
            prepared, model, config, indices, profiles.__getitem__, actual, shift
        )
    assert [call.args[0].shape for call in chol.call_args_list] == [
        (2, rank, rank),
        (1, rank, rank),
    ]

    # Independent dense oracle for a Gaussian spectrum behind a transmission screen.
    covariance = model.factor @ model.factor.T + np.diag(model.absorption_variance)
    expected = np.full_like(actual, np.nan)
    for i in indices:
        a = profiles[i]
        expected[i] = (
            multivariate_normal.logpdf(
                prepared.flux,
                mean=a * model.mean,
                cov=np.outer(a, a) * covariance + np.diag(prepared.noise_variance),
            )
            - shift
        )
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("case", ["null", "one", "four"])
def test_two_parity_contracts(tmp_path, case, record_property):
    device = os.environ.get("GPDLA_TEST_DEVICE", "cpu")
    if device == "cuda":
        assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name()
    cfg = Config.desi_y3(
        filter_low_likelihood=True, experimental_multi_absorber=True, max_absorbers=4
    )
    scalar = Finder(cfg)
    spec = make_spectrum(case, cfg, scalar.model, scalar.grid)
    freeze_control(scalar, spec, TARGETID, SKY, tmp_path)
    accelerated = Finder(
        cfg.replace(likelihood_backend="torch", likelihood_device=device)
    )
    report = check_sightline(
        accelerated, spec, TARGETID, SKY, tmp_path, tmp_path / "torch.fits"
    )
    record_property("parity", json.dumps(report))
    assert report["passed"], report
    assert report["fixed_work"]["profiles"] > 0
    gold = json.loads((tmp_path / "gold.json").read_text())
    measured = report["end_to_end"]["spectrum"]
    assert measured["detections"] == gold["final"]["discrete"]["detections"]
    assert measured["selected_model"] == gold["final"]["discrete"]["selected"]
    assert measured["p_absorber"] == pytest.approx(
        gold["final"]["p_absorber"], abs=1e-10
    )
    np.testing.assert_allclose(
        measured["catalogue_z_dla"],
        gold["final"]["columns"]["Z_DLA"],
        atol=1e-10,
        rtol=0,
    )
    assert (
        gold["final"]["discrete"]["selected"] == {"null": 0, "one": 2, "four": 4}[case]
    )
    for key, value in accelerated.config.likelihood_provenance.items():
        assert (
            read_catalogue_metadata(tmp_path / "torch.fits")["GPDLF_" + key.upper()]
            == value
        )
    if case == "null":
        baseline = scalar.run(spec, targetid=1)
        fit = accelerated.run(spec, targetid=2)
        assert fit.completed
        mixed = [baseline, fit]
        with pytest.raises(ValueError, match="likelihood_backend"):
            results_to_catalogue(mixed, detection_threshold=0.0)
        cat = results_to_catalogue([fit], detection_threshold=0.0)
        meta = read_catalogue_metadata(write_catalogue(tmp_path / "extended.fits", cat))
        assert all(
            meta["GPDLF_" + k.upper()] == v
            for k, v in accelerated.config.likelihood_provenance.items()
        )


def test_resampling_divergence_is_diagnostic_only():
    left = [np.array([1, 3]), np.array([0, 1])]
    right = [np.array([1, 3]), np.array([0, 0])]
    assert first_divergence(left, right) == {
        "rung": 3,
        "draw": 1,
        "reference": 1,
        "actual": 0,
    }
    final = {
        "discrete": {"selected": 0, "candidates": []},
        "log_evidence": [0.0, 1.0],
        "screening_score": 1.0,
        "posterior": [0.2, 0.8],
        "p_absorber": 0.8,
        "columns": {},
    }
    assert compare_final(final, dict(final)) == []
    changed = {**final, "discrete": {"selected": 1, "candidates": []}}
    assert compare_final(final, changed) == ["selected"]


@pytest.mark.parametrize(
    ("drop_last", "extra_shift"),
    [(True, 0.0), (False, 1.0)],
    ids=["missing-score", "wrong-normalization"],
)
def test_fixed_work_detects_an_error_in_finders_scorer(drop_last, extra_shift):
    from parity.public_desi import FIXTURE, read_manifest

    manifest, config = read_manifest()
    target = FIXTURE / str(manifest["targets"][0]["targetid"])
    passes = json.loads((target / "gold.json").read_text())["passes"]
    original = evidence._score_profiles

    def faulty_scorer(prepared, model, config, indices, profile_at, scores, shift):
        indices = indices[:-1] if drop_last else indices
        original(
            prepared, model, config, indices, profile_at, scores, shift + extra_shift
        )

    with (
        np.load(target / "work.npz") as work,
        patch.object(evidence, "_score_profiles", faulty_scorer),
    ):
        report = fixed_work_check(work, passes, config)
    assert not report["passed"]


def test_changed_archived_draw_does_not_fail_a_matching_catalogue(tmp_path):
    from parity.public_desi import FIXTURE, read_manifest, read_spectrum

    manifest, cfg = read_manifest()
    target = next(t for t in manifest["targets"] if t["targetid"] == 39627580940223836)
    tid = target["targetid"]
    source = FIXTURE / str(tid)
    shutil.copyfile(source / "gold.json", tmp_path / "gold.json")
    with np.load(source / "work.npz", allow_pickle=False) as stored:
        work = dict(stored)
    actual = int(work["draw_0"][0])
    changed = (actual + 1) % cfg.num_samples
    work["draw_0"][0] = changed
    np.savez(tmp_path / "work.npz", **work)
    report = check_sightline(
        Finder(cfg),
        read_spectrum(target),
        tid,
        target["sky"],
        tmp_path,
        tmp_path / "unchanged-catalogue.fits",
    )
    assert report["end_to_end"]["first_resampling_divergence"] == {
        "rung": 2,
        "draw": 0,
        "reference": changed,
        "actual": actual,
    }
    assert report["passed"]
