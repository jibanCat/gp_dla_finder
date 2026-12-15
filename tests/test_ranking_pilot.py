"""Regression tests for the toy proposal rankings, independent of the M2 oracle."""

from pathlib import Path

import numpy as np
import pytest

from gp_dla_finder.gp.likelihood import log_mvnpdf_low_rank


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "tools" / "explorations")
    )
    import ranking_pilot
    from proposal_pilot import PilotGrid

    def forbid(*args, **kwargs):
        pytest.fail("ranking must be frozen before exact M2 scoring")

    monkeypatch.setattr(PilotGrid, "pair_scores", forbid)
    monkeypatch.setattr(PilotGrid, "enumerate_pairs", forbid)
    return ranking_pilot, PilotGrid()


def test_fixed_blocks_and_remainder(pilot):
    ranking, grid = pilot
    blocks = ranking.RedshiftBlocks(grid)
    tied = blocks.ranks(np.ones(len(blocks.grouped)))
    np.testing.assert_array_equal(tied, blocks.block + 1)
    for case_id, arms in enumerate(ranking.freeze(grid).values()):
        base = arms["H3-B"]
        np.testing.assert_array_equal(arms["H3-B8"].rank, base.rank)
        for name, stream in ranking.STREAMS.items():
            arm = arms[name]
            np.testing.assert_array_equal(arm.weights, base.weights)
            size = 512 if name == "H3-B8" else 256
            assert len(arm.fixed) == size
            np.testing.assert_array_equal(
                arm.fixed, np.flatnonzero(arm.rank <= size // 64)
            )
            assert np.all(arm.rho[arm.fixed] == 1)
            assert np.all((arm.rho > 0) & (arm.rho <= 1))
            np.testing.assert_allclose(arm.rho[arm.remaining].sum(), 1024 - size)
            ids = arm.draw([6062, case_id, stream, 0])
            assert len(ids) == len(np.unique(ids)) == 1024
            np.testing.assert_array_equal(ids[:size], arm.fixed)


def test_gp_ranks_the_product_of_broadened_templates(pilot):
    ranking, grid = pilot
    from multiplicity import NOISE_SIGMA

    scores = ranking.gp_scores(grid)
    for h in (0, ranking.BATCH, -1):
        t = grid.singles[grid.left[h]] * grid.singles[grid.right[h]]
        expected = [
            log_mvnpdf_low_rank(
                y,
                grid.mean * t,
                (grid.factor * t)[:, None],
                np.full_like(t, NOISE_SIGMA**2),
            )
            for y in grid.fluxes
        ]
        np.testing.assert_allclose(scores[:, h], expected, rtol=0, atol=1e-9)


def test_blend_score_keeps_totals_above_the_single_column_grid(pilot):
    ranking, grid = pilot
    scores = ranking.blend_scores(grid)
    # The final admissible pair includes two maximum-column atoms.
    n = np.tile(ranking.GRID_LOG_NHI, ranking.GRID_Z.size)
    for h in (0, ranking.BATCH, -1):
        i, j = grid.left[h], grid.right[h]
        columns = 10.0 ** n[[i, j]]
        center = np.average(grid.z[[i, j]], weights=columns)
        total = np.log10(columns.sum())
        if h == -1:
            assert total > n.max()
        kernel = np.exp(
            -0.5 * (((center - grid.z) / (0.125 / 31)) ** 2 + ((total - n) / 0.2) ** 2)
        )
        for row, log_one in enumerate(grid.log_one):
            weights = np.exp(log_one - log_one.max())
            expected = np.average(kernel, weights=weights)
            np.testing.assert_allclose(scores[row, h], expected, rtol=1e-10, atol=0)


def test_independent_flux_seeds_preserve_the_fixed_pilot(pilot):
    _, grid = pilot
    from proposal_pilot import PilotGrid

    # Changing a single seed must leave the other mock and all templates untouched.
    first = PilotGrid(flux_seeds=[[6063, 0, 0], 701])
    second = PilotGrid(flux_seeds=[[6063, 0, 0], [6063, 1, 0]])
    np.testing.assert_array_equal(first.fluxes[1], grid.fluxes[1])
    np.testing.assert_array_equal(first.fluxes[0], second.fluxes[0])
    np.testing.assert_array_equal(grid.raw, second.raw)
    assert np.all(np.any(second.fluxes != grid.fluxes, axis=1))
    with pytest.raises(ValueError):
        PilotGrid(flux_seeds=[701])


def test_fresh_draws_precede_scoring_and_keep_the_budget(pilot, monkeypatch):
    _, grid = pilot
    import fresh_pilot as fresh

    # The pilot fixture raises on any access to an exact M2 likelihood.
    monkeypatch.setattr(fresh, "REPEATS", 2)
    monkeypatch.setattr(fresh, "SHAPE", (2, 4, 2))
    draws = fresh.select_fresh(grid)
    assert np.unique(draws.fluxes.reshape(4, -1), axis=0).shape[0] == 4
    assert np.all((draws.rho > 0) & (draws.rho <= 1))
    for ids in draws.ids.reshape(-1, 1024):
        assert np.unique(ids).size == 1024
    for m, size in enumerate((0, 256, 512, 256)):
        assert (draws.rho[:, m, :, :size] == 1).all()
    # Complete sets are stored in pair-ID order, independently of the block ranks.
    for g, r in np.ndindex(2, 2):
        assert np.isin(draws.ids[g, 1, r, :256], draws.ids[g, 2, r, :512]).all()


def test_fresh_estimator_uses_the_full_prior_and_counts_each_pair_once(pilot):
    from fresh_pilot import log_estimate

    # Known term 2 plus sampled term 3 with inclusion 1/2, on a three-pair grid.
    actual = log_estimate(np.log([2.0, 3.0]), np.array([1.0, 0.5]), 3)
    assert actual == pytest.approx(np.log(8.0 / 3.0))
