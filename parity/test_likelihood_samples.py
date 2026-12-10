"""Compare individual FP64 log likelihoods on the upstream DESI sample tuples."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from parity.likelihood_tolerances import SAMPLE_LOG_LIKELIHOOD_ATOL
from parity.public_desi import FIXTURE, read_manifest, verify_file

from gp_dla_finder.gp._torch_likelihood import prepare_profile_likelihood
from gp_dla_finder.gp.likelihood import log_mvnpdf_low_rank


@pytest.mark.parametrize(
    "target", read_manifest()[0]["targets"], ids=lambda t: str(t["targetid"])
)
def test_sample_log_likelihoods(target, record_property):
    """One transmission in, one raw log density out, before any evidence reduction."""
    directory = FIXTURE / str(target["targetid"])
    for name in ("gold.json", "work.npz"):
        verify_file(directory / name, target["gold_sha256"][name])
    rungs = json.loads((directory / "gold.json").read_text())["passes"]
    device = os.environ.get("GPDLA_TEST_DEVICE", "cpu")
    record_property("torch_version", str(torch.__version__))
    record_property("device", device)

    with np.load(directory / "work.npz", allow_pickle=False) as work:
        prepared = SimpleNamespace(
            flux=work["flux"], noise_variance=work["noise_variance"]
        )
        model = SimpleNamespace(
            mean=work["mean"],
            factor=work["factor"],
            absorption_variance=work["absorption_variance"],
        )
        torch_score = prepare_profile_likelihood(prepared, model, device)
        assert rungs
        for i, rung in enumerate(rungs):
            profiles = work[f"profiles_{i}"]
            tuples = work[f"tuples_{i}"]
            upstream = work[f"scores_{i}"]  # Raw scores from the pinned old GP.
            assert len(profiles) > 0 and tuples.shape == (len(profiles), rung)
            batched = torch_score(profiles)
            assert batched.shape == (len(profiles),) and batched.dtype == np.float64

            for absorption, indices, old, batch in zip(
                profiles, tuples, upstream, batched, strict=True
            ):
                scalar = log_mvnpdf_low_rank(
                    prepared.flux,
                    model.mean * absorption,
                    model.factor * absorption[:, None],
                    model.absorption_variance * absorption**2 + prepared.noise_variance,
                )
                single = torch_score(absorption[None, :]).item()
                sample = dict(
                    targetid=target["targetid"],
                    rung=rung,
                    qmc_tuple=indices.tolist(),
                    upstream=old.item(),
                    scalar=float(scalar),
                    torch_single=single,
                    torch_batch=batch.item(),
                )
                record_property("sample", json.dumps(sample))
                # Both Torch call shapes must agree with each scalar reference.
                for score in (single, batch):
                    assert abs(score - scalar) <= SAMPLE_LOG_LIKELIHOOD_ATOL, sample
                    assert abs(score - old) <= SAMPLE_LOG_LIKELIHOOD_ATOL, sample
                assert abs(scalar - old) <= SAMPLE_LOG_LIKELIHOOD_ATOL, sample
