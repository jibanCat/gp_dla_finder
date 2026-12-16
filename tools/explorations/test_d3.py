"""Local invariants for D3. No spectra or archived results are needed."""

from types import SimpleNamespace

import d3
import d3_run
import numpy as np
import pytest


def test_frozen_moments_include_repeats_and_equality():
    bounds = np.array([[3, 4], [17, 22], [3, 4], [17, 22]])
    a = [3.1, 20, 3.25, 18]
    states = np.array([a, a, [3.2, 21, 3.1, 21], [3.3, 19, 3.7, 18]])
    means, scales = d3.freeze(states, bounds)
    expected = (states[:3] - bounds[:, 0]) / np.ptp(bounds, axis=1)
    np.testing.assert_allclose(means[0], expected.mean(axis=0))
    np.testing.assert_allclose(
        scales[0], 2 * np.cov(expected.T, bias=True) + 1e-8 * np.eye(4)
    )
    np.testing.assert_array_equal(scales[1], 1e-8 * np.eye(4))
    with pytest.raises(ValueError, match="Missing pilot"):
        d3.freeze(states[:3], bounds)


def test_untruncated_proposals_and_density():
    means = np.array([[0.25] * 4, [0.75] * 4])
    scales = np.array([np.eye(4) * 0.03, np.eye(4) * 0.025])
    u, labels = d3.sample(means, scales, 42, 2000)
    # Both local proposals can cross the split and leave the cube.
    assert np.any((labels == 1) & (u[:, 2] > 0.5))
    assert np.any((labels == 2) & (u[:, 2] <= 0.5))
    assert not d3.inside_cube(u).all()
    assert d3.inside_cube(u[labels == 0]).all()
    np.testing.assert_allclose(
        d3.log_density(u, means, scales),
        d3.control_log_density(u, means, scales),
        rtol=0,
        atol=1e-10,
    )


def test_realized_sides_and_empirical_quantiles():
    z = np.array([3.1, 3.2, 3.25, 3.3, 3.4, 9.0])
    theta = np.tile(z[:, None], (1, 4))
    logpost = np.array([0.0] * 5 + [-np.inf])
    logq = -np.log([1, 2, 3, 2, 2, 100])
    result = d3.summarize(theta, logpost, logq)
    np.testing.assert_allclose(result["probability"], [0.6, 0.4])
    assert result["lower"]["ess"] == pytest.approx(36 / 14)
    assert result["upper"]["ess"] == pytest.approx(2)
    assert result["upper"]["top1"] == pytest.approx(0.5)
    assert result["global"]["top1"] == pytest.approx(0.3)
    assert result["global"]["top10"] == pytest.approx(1)
    assert result["quantiles"][2] == [3.2, 3.25, 3.4]
    with pytest.raises(ArithmeticError, match="positive side"):
        d3.summarize(theta[:3], logpost[:3], logq[:3])


def test_distinguish_failure_from_inconclusive():
    rows = [
        dict(
            index=p,
            n=n,
            repeat=r,
            valid=True,
            probability=[0.5, 0.5],
            quantiles=[[0, 1, 2] for _ in range(4)],
            failures=[],
        )
        for p, n, r in d3.JOBS
    ]
    assert d3.assess(rows)["decision"] == "PASS"
    assert d3.assess(rows[:-1])["decision"] == "INCONCLUSIVE"
    rows[-1]["probability"] = [0.54, 0.46]
    assert d3.assess(rows)["failed_checks"] == ["probability_large"]
    rows[0]["probability"] = [0.48, 0.52]
    rows[0]["quantiles"][3][2] = 2.21
    result = d3.assess(rows)
    assert result["decision"] == "FAIL"
    assert result["failed_checks"] == [
        "probability_all",
        "probability_large",
        "quantile_range",
    ]
    rows[-1]["valid"] = False
    assert d3.assess(rows)["decision"] == "INCONCLUSIVE"


@pytest.mark.parametrize("n", [8192, 32768])
def test_per_batch_limits(n):
    global_min, side_min = d3.LIMITS[n]
    row = {
        "n": n,
        "global": dict(ess=global_min, top1=0.01, top10=0.05),
        "lower": dict(ess=side_min, top1=0.02, top10=0.10),
        "upper": dict(ess=side_min, top1=0.02, top10=0.10),
    }
    assert d3.failures(row) == []
    row["lower"]["ess"] -= 1
    row["upper"]["top10"] += 1e-5
    assert d3.failures(row) == ["lower.ess", "upper.top10"]


def test_mismatched_replay_retains_draws_but_cannot_be_used(tmp_path, monkeypatch):
    draws = np.ones((4, 3, 4))
    score = SimpleNamespace(bounds=np.tile([0, 1], (4, 1)))
    monkeypatch.setattr(
        d3_run, "pilot", lambda *_: (draws, {"draws_sha256": "mismatch"})
    )
    meta = {}
    with pytest.raises(ValueError, match="archived baseline"):
        d3_run.proposal(tmp_path, score, 0, meta)
    assert meta["draws_sha256"] == "mismatch"
    with np.load(tmp_path / "p0.npz") as saved:
        assert set(saved.files) == {"draws", "bounds"}
        np.testing.assert_array_equal(saved["draws"], draws)
