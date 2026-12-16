"""Analytic geometry, quantile and split tests without spectra or GP calls."""

import json

import numpy as np
import pytest
from ref_cdf import CUT, LEVELS, _peak_record, node_quantiles, summary, volumes


def test_geometry():
    lo = [[0, 0, y, 0] for y in (0, 1.25, -2, 0.75)]
    hi = [[1, 2, y + 1, 3] for _, _, y, _ in lo]
    # Triangle, rectangle, empty, rectangle missing a triangle.
    expected = [0.75**2 / 2, 1, 0, 1 - 0.25 / 2]
    np.testing.assert_allclose(volumes(lo, hi, 0.25), 6 * np.array(expected))
    np.testing.assert_array_equal(volumes(hi, lo, 0.25), np.zeros(4))
    assert volumes([[2, 3]], [[3, 5]], 0.25)[0] == 2


def test_clipped_uniform():
    # Both z axes on [0,1], with a gap of 0.2. The uniform leaf readout has
    # triangular marginals in z and uniform marginals in each log column.
    result = summary(
        [[0, 2, 0, 4]], [[1, 3, 1, 6]], 0.2, [1], [[0.2, 2.5, 0.8, 5]], [1], False
    )
    expected = [
        0.8 * (1 - np.sqrt(1 - LEVELS)),
        2 + LEVELS,
        0.2 + 0.8 * np.sqrt(LEVELS),
        4 + 2 * LEVELS,
    ]
    np.testing.assert_allclose(result["volume"], expected, rtol=1e-14)
    assert result["peaks"] == []


def test_global_quantiles_and_first_crossing():
    # Half the probability on each of two disjoint intervals. The first
    # crossing is the lower interval's upper endpoint for the continuous CDF.
    points = [[5, 3], [1, 4], [5, 3]]
    result = summary(
        [[0, 3], [4, 2]], [[2, 5], [6, 4]], 0, [0.5, 0.5], points, [1, 2, 1], False
    )
    np.testing.assert_allclose(result["volume"][0], [0.64, 2, 5.36])
    np.testing.assert_array_equal(result["node"], [[1, 1, 5], [3, 3, 4]])
    with pytest.raises(ValueError):
        node_quantiles(points, [0, 0, 0])


def test_focal_mass_and_equality():
    lo = [[3.20, 17.2, 3.235, 17.2], [3.20, 17.2, CUT, 17.2]]
    hi = [[3.23, 22.5, CUT, 22.5], [3.23, 22.5, 3.270, 22.5]]
    points = [[3.22, 19, CUT, 21], [3.22, 20, 3.2601, 18]]
    result = summary(lo, hi, 0.001, [1, 3], points, [1, 3], True)
    json.dumps(result, allow_nan=False)
    assert len(result["peaks"]) == 4
    for rec in result["peaks"]:
        np.testing.assert_allclose(rec["side_mass"], [0.25, 0.75])
        assert not rec["pass"]
        left = rec["edges"].index(CUT)
        if rec["readout"] == "node":
            assert rec["masses"][left - 1] == 0.25
        else:
            np.testing.assert_allclose(rec["masses"][:left], 0.25 / left)


def test_interior_peaks():
    def record(masses):
        return _peak_record("node", 1, np.arange(9), 4, np.array(masses))

    ok = record([0, 0.10, 0.10, 0, 0, 0.40, 0.40, 0])
    assert ok["pass"] and ok["peak_bins"] == [1, 5]
    # A peak at the edge, too little side mass or excess in a touching bin.
    assert not record([0.20, 0, 0, 0, 0, 0.80, 0, 0])["pass"]
    assert not record([0, 0.04, 0, 0, 0, 0.96, 0, 0])["pass"]
    assert not record([0, 0.25, 0, 0.025, 0, 0.725, 0, 0])["pass"]
