"""Analytic reference-mesh tests. No spectra, likelihoods or sampler state."""

import numpy as np
import pytest
from ref_cdf import CUT, volumes
from ref_mesh import mesh, rules, validate_mesh

GAP = 3000 / 299792.458


@pytest.mark.parametrize("layout", (1, 2))
@pytest.mark.parametrize("d", (2, 4))
def test_tensor_rule_on_unclipped_rectangle(layout, d):
    lo = np.array([0.0, 2.0, 2.0, 0.0])[:d]
    hi = np.array([1.0, 4.0, 3.0, 3.0])[:d]
    points, weights = rules(lo, hi, 0.25, layout)
    assert points.shape == (1, 2**d + 1, d)
    assert weights.shape == points.shape[:2]
    assert np.all((lo < points) & (points < hi))
    np.testing.assert_allclose(points[0, -1], (lo + hi) / 2)
    volume = np.prod(hi - lo)
    np.testing.assert_allclose(weights[0, :-1], volume / 2**d)
    np.testing.assert_allclose(weights[0, -1], volume)
    # Two Gauss points per axis integrate the product of cubics exactly.
    values = np.prod(points[0, :-1] ** 3, axis=1)
    expected = np.prod((hi**4 - lo**4) / 4)
    np.testing.assert_allclose(weights[0, :-1] @ values, expected, rtol=1e-13)


@pytest.mark.parametrize("layout", (1, 2))
def test_clipped_triangle_and_opposite_nesting(layout):
    lo = np.array([0.0, 2.0, 0.0, 0.0])
    hi = np.array([1.0, 4.0, 1.0, 3.0])
    points, weights = rules(lo, hi, 0.25, layout)
    assert points.shape == (1, 17, 4)
    assert np.all((lo < points) & (points < hi))
    assert np.all(points[..., 2] - points[..., 0] > 0.25)
    midpoint = [0.1875, 3, 0.625, 1.5] if layout == 1 else [0.375, 3, 0.8125, 1.5]
    np.testing.assert_allclose(points[0, -1], midpoint)
    # The redshift triangle has area 0.75**2/2 and centroid (0.25, 0.75).
    volume = 6 * 0.75**2 / 2
    assert np.all(weights > 0)
    np.testing.assert_allclose(weights[0, -1], volume)
    w = weights[0, :-1] / volume
    np.testing.assert_allclose(w.sum(), 1)
    np.testing.assert_allclose(w @ points[0, :-1], [0.25, 3, 0.75, 1.5])
    x, y = points[0, :-1, 0], points[0, :-1, 2]
    np.testing.assert_allclose(w @ (x * y), 0.75 * 0.25 / 3 + 0.75**2 / 4)


@pytest.mark.parametrize("layout", (1, 2))
def test_kink_produces_two_smooth_slabs(layout):
    lo = np.array([0.0, 2.0, 0.75, 0.0])
    hi = np.array([1.0, 4.0, 1.75, 3.0])
    points, weights = rules(lo, hi, 0.25, layout)
    assert points.shape == (2, 17, 4)
    assert weights.shape == (2, 17)
    assert np.all(points[..., 2] - points[..., 0] > 0.25)
    assert np.all(weights > 0)
    # Half the rectangle is intact. The other half loses a triangle.
    expected = 6 * np.array([0.5 - 0.5**2 / 2, 0.5])
    np.testing.assert_allclose(np.sort(weights[:, :-1].sum(axis=1)), expected)
    np.testing.assert_allclose(np.sort(weights[:, -1]), expected)


@pytest.mark.parametrize("layout", (1, 2))
@pytest.mark.parametrize("top", (0.125, 0.25))
def test_infeasible_or_zero_volume_cell_has_no_nodes(layout, top):
    lo = np.zeros(4)
    hi = np.array([1.0, 1.0, top, 1.0])
    points, weights = rules(lo, hi, 0.25, layout)
    assert points.shape == (0, 17, 4)
    assert weights.shape == (0, 17)


@pytest.mark.parametrize("layout", (1, 2))
@pytest.mark.parametrize("d,focal", [(2, False), (4, False), (4, True)])
def test_discovery_tiles_both_domains_and_fits_first_quota(layout, d, focal):
    z = np.linspace(3.2, 3.27, 3)
    h = [17.2, 22.5]
    bounds = np.array([[z[0], z[1]], h, [z[1], z[2]], h])[:d]
    regions = mesh(bounds, GAP, layout, focal)
    assert len(regions) == (2 if focal else 1)
    assert validate_mesh(regions, bounds, GAP, layout) <= 1e-10
    expected = [(z[1] - z[0]) * (h[1] - h[0])]
    if d == 4:
        # The gap removes a single right triangle entirely below the cut.
        red_top = CUT if focal else z[2]
        expected = [
            ((z[1] - z[0]) * (red_top - z[1]) - GAP**2 / 2) * (h[1] - h[0]) ** 2
        ]
        if focal:
            expected.append((z[1] - z[0]) * (z[2] - CUT) * (h[1] - h[0]) ** 2)

    for i, cells in enumerate(regions):
        lo, hi = np.asarray(cells).transpose(1, 0, 2)
        assert np.all(hi > lo)
        assert list(map(tuple, lo)) == sorted(map(tuple, lo))
        volume = volumes(lo, hi, GAP)
        assert np.all(volume > 0)
        np.testing.assert_allclose(volume.sum(), expected[i], rtol=1e-10)
        for axis, (a, b) in enumerate(bounds):
            if axis % 2:
                edges = np.linspace(a, b, 6)
                if layout == 2:
                    edges[1:-1] += (b - a) / 15
            else:
                edges = np.linspace(a, b, 20 + layout)
                if axis == 2 and focal:
                    edges = np.unique(np.append(edges, CUT))
                    edges = edges[edges <= CUT] if i == 0 else edges[edges >= CUT]
            actual = np.unique(np.r_[lo[:, axis], hi[:, axis]])
            np.testing.assert_allclose(actual, edges, rtol=0, atol=1e-14)

        # The number of smooth slabs depends only on the redshift intervals.
        _, first, counts = np.unique(
            np.c_[lo[:, ::2], hi[:, ::2]], axis=0, return_index=True, return_counts=True
        )
        cost = sum(
            n * rules(lo[k], hi[k], GAP, layout)[1].size
            for k, n in zip(first, counts, strict=True)
        )
        assert 0 < cost <= (31_250 if d == 2 else 300_000)


def test_geometry_checker_detects_missing_cell():
    bounds = np.array([[3.2, 3.25], [17.2, 22.5]])
    regions = mesh(bounds, GAP, 1, False)
    regions[0].pop()
    assert validate_mesh(regions, bounds, GAP, 1) > 1e-10
