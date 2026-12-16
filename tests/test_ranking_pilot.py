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


def test_factorial_cutoffs_preserve_the_ranking_and_seed_budget(pilot):
    _, grid = pilot
    import factorial_pilot as fp

    assert len({fp.STREAMS[name] for name in fp.ARMS}) == 4
    for arms in fp.factorial_designs(grid).values():
        for small, large in (("H3-B", "H3-B8"), ("H4", "H4-B8")):
            first, second = arms[small], arms[large]
            np.testing.assert_array_equal(first.rank, second.rank)
            np.testing.assert_array_equal(arms["H3-B"].weights, second.weights)
            assert np.isin(first.fixed, second.fixed).all()
            assert first.fixed.size == 256 and second.fixed.size == 512
            for arm in (first, second):
                assert np.all((arm.rho > 0) & (arm.rho <= 1))
                np.testing.assert_allclose(arm.rho.sum(), 1024)


def test_factorial_selection_checks_cached_inputs_before_scoring(pilot, monkeypatch):
    import factorial_pilot as fp

    monkeypatch.setattr(fp, "REPEATS", 1)
    monkeypatch.setattr(fp, "SEEDS", 2)
    grid = fp.PilotGrid(flux_seeds=[[6063, g, 0] for g in range(2)])
    # No log2 key is available. Live scoring also fails under this fixture.
    cache = dict(
        fluxes=grid.fluxes[:, None],
        log1=grid.log_one[:, None],
        left=grid.left,
        right=grid.right,
    )
    ids, rho, ranks = fp.select(cache)
    assert ids.shape == (2, 4, 1, 2, 1024)
    for g, m, r, s in np.ndindex(ids.shape[:-1]):
        draw = ids[g, m, r, s]
        assert np.unique(draw).size == 1024
        fixed = np.flatnonzero(ranks[g, m, r] <= (4 if m % 2 == 0 else 8))
        np.testing.assert_array_equal(draw[: fixed.size], fixed)
        np.testing.assert_array_equal(rho[g, m, r, fixed], 1)
    cache["fluxes"] = cache["fluxes"][::-1]
    with pytest.raises(AssertionError):
        fp.select(cache)


def test_factorial_errors_peak_and_odds_use_different_scales(pilot):
    import factorial_pilot as fp

    # Exact Z2 = 4, Z1 = 1.1 and prior ratio 1/4. Only the second draw
    # reverses M1/M2, despite both estimates sharing the certain pair.
    log2 = np.log([[[2.0, 1.0, 9.0]]])
    ids = np.array([[[[[0, 1], [0, 2]]]]])
    rho = np.array([[[[1.0, 0.75, 0.25]]]])
    ranks = np.array([[[[1, 2, 3]]]])
    data = fp.evaluate(np.log([[[1.1]]]), log2, ids, rho, ranks)
    expected = np.log(np.array([2 + 1 / 0.75, 2 + 9 / 0.25]) / 12)
    np.testing.assert_allclose(data["errors"].ravel(), expected)
    np.testing.assert_array_equal(data["flips"].ravel(), [False, True])
    np.testing.assert_array_equal(data["peak_hits"].ravel(), [False, True])
    np.testing.assert_array_equal(data["drawn_peak"].ravel(), [0, 2])
    assert data["peak_rank"].item() == 3
    assert data["peak_share"].item() == pytest.approx(0.75)
    assert data["peak_rho"].item() == pytest.approx(0.25)
    with pytest.raises(ValueError, match="complete finite"):
        fp.evaluate(np.log([[[1.1]]]), log2[:, :, :2], ids, rho, ranks)


def test_factorial_signed_errors_and_strict_thresholds(pilot):
    import factorial_pilot as fp

    e = np.array([[-2.0, -0.25], [0.25, 1.0]])
    flips = np.array([[True, False], [True, True]])
    stats = fp.metrics(e, flips, np.array([[0.1], [-0.1]]))
    assert stats["mean_signed"] == -0.25
    assert stats["p99_abs"] == pytest.approx(1.97)
    assert stats["over_025"] == 2
    assert stats["below_minus_1"] == 1
    assert stats["above_plus_1"] == 0
    assert stats["m1_to_m2"] == 2
    assert stats["m2_to_m1"] == 1


def test_holdout_uses_the_frozen_eight_block_rules(pilot):
    import factorial_pilot as fp
    import holdout_pilot as hp

    _, grid = pilot
    reference = fp.factorial_designs(grid)
    blocks, templates = hp.RedshiftBlocks(grid), hp.ProductTemplates(grid)
    for i, case in enumerate(fp.SPECTRA):
        arms, timings = hp.build_designs(grid, blocks, templates, i)
        assert len(timings) == 3
        for name, arm in zip(hp.ARMS, arms, strict=True):
            expected = reference[case][name]
            np.testing.assert_array_equal(arm.rank, expected.rank)
            np.testing.assert_array_equal(arm.fixed, expected.fixed)
            np.testing.assert_array_equal(arm.rho, expected.rho)
            seed = [98, i, hp.STREAMS[name]]
            np.testing.assert_array_equal(arm.draw(seed), expected.draw(seed))


def test_holdout_event_union_and_pair_attribution(pilot):
    from holdout_pilot import event_rows

    # One overlap, a reversal alone and a large error alone. Neither boundary
    # (+1 or -1) is a large error. Axes are cell, arm, sightline and seed.
    errors = np.array([[[1.5, -1.0], [0.0, 1.0]], [[0.4, 0.0], [0.0, -1.3]]])[None]
    odds = np.array([[-0.3, 2.0]])
    margins = odds[:, None, :, None]
    results = {
        "errors": errors,
        "log_odds": odds,
        "flips": (margins > 0) != (margins + errors > 0),
        "drawn_peak": np.broadcast_to(
            np.array([2, 1])[None, :, None, None], errors.shape
        ),
    }
    # Both arms draw the exact peak (0), but their largest weighted terms
    # differ and each arm misses the other arm's largest weighted term.
    ids = np.broadcast_to(
        np.array([[0, 2], [0, 1]])[None, :, None, None], (*errors.shape, 2)
    )
    log2 = np.log([[[4, 3, 2, 1], [4, 3, 2, 1]]])
    rho = np.repeat(np.array([[[[1, 0.5, 0.2, 0.3]], [[1, 0.4, 0.3, 0.3]]]]), 2, axis=2)
    ranks = np.repeat(np.array([[[[1, 9, 11, 10]], [[1, 12, 9, 11]]]]), 2, axis=2)

    events = list(event_rows(results, log2, ids, rho, ranks))
    assert [(e["arm"], e["sightline"], e["seed"], e["reversal"]) for e in events] == [
        ("H3-B8", 0, 0, 1),
        ("H4-B8", 0, 0, 1),
        ("H4-B8", 1, 1, 0),
    ]
    assert events[-1]["error"] == -1.3
    assert events[-1]["log_odds"] == 2.0
    for event, drawn, missed in ((events[0], 2, 1), (events[1], 1, 2)):
        for prefix, pair in (("drawn", drawn), ("missed", missed)):
            assert event[f"{prefix}_id"] == pair
            assert event[f"{prefix}_share"] == pytest.approx([0.4, 0.3, 0.2, 0.1][pair])
            for j, arm in enumerate(("product", "gp")):
                assert event[f"{prefix}_{arm}_rank"] == ranks[0, j, 0, pair]
                assert event[f"{prefix}_{arm}_rho"] == rho[0, j, 0, pair]


def test_dense_holdout_scores_match_normalized_bivariate_gaussian(pilot):
    from check_holdout import dense_scores

    transmission = np.array([1.0, 0.5])
    mean = (0.93 + 0.04 * np.cos(3)) * transmission
    residuals = np.array([[0.0, 0.0], [0.1, 0.2], [0.1, -0.2]])
    # Closed-form determinant and inverse for attenuated modes 0.05 and 0.075.
    a, b = 0.19**2 + 0.05**2, 0.19**2 + 0.075**2
    c = 0.05 * 0.075
    det = a * b - c**2
    x, y = residuals.T
    quadratic = (b * x**2 - 2 * c * x * y + a * y**2) / det
    expected = -np.log(2 * np.pi) - 0.5 * (np.log(det) + quadratic)
    actual = dense_scores(mean + residuals, transmission)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
