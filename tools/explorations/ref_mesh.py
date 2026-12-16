"""Deterministic positive quadrature for one or two assigned absorbers."""

from functools import lru_cache
from itertools import product

import numpy as np
from ref_cdf import CUT, volumes


@lru_cache(maxsize=2)
def stencil(d):
    shift = 0.5 / np.sqrt(3)
    faces = np.array(list(product((-1.0, 1.0), repeat=d)))
    unit = np.vstack([0.5 + shift * faces, np.full(d, 0.5)])
    return unit, np.r_[np.full(2**d, 1.0 / 2**d), 1.0], faces


def mesh(bounds, gap, layout, focal):
    """Initial feasible rectangles in deterministic coordinate order."""
    axes = []
    for j, (a, b) in enumerate(bounds):
        n = 5 if j % 2 else 19 + layout
        cuts = np.linspace(a, b, n + 1)
        if j % 2 and layout == 2:
            cuts[1:-1] += (b - a) / (3 * n)
        if j == 2 and focal:
            cuts = np.unique(np.r_[cuts, CUT])
        axes.append(list(zip(cuts[:-1], cuts[1:], strict=True)))
    arrays = np.array(list(product(*axes)))
    lo, hi = arrays[:, :, 0], arrays[:, :, 1]
    positive = volumes(lo, hi, gap) > 0
    regions = [[], []] if focal else [[]]
    for i in np.flatnonzero(positive):
        side = int(focal and lo[i, 2] >= CUT)
        regions[side].append((lo[i].copy(), hi[i].copy()))
    return regions


def slabs(lo, hi, gap, layout):
    """Return outer intervals, clipped where the available inner width changes."""
    if len(lo) == 2:
        return [(lo[0], hi[0])]
    if layout == 1:
        a, kink, b = max(lo[2], lo[0] + gap), hi[0] + gap, hi[2]
    else:
        a, kink, b = lo[0], lo[2] - gap, min(hi[0], hi[2] - gap)
    if b <= a:
        return []
    return [(a, kink), (kink, b)] if a < kink < b else [(a, b)]


def rules(lo, hi, gap, layout):
    """Per smooth slab return the Gauss nodes then a midpoint comparator.

    The final column of weights belongs only to the comparator. All weights
    include the physical volume element. The gap condition is applied once.
    """
    lo, hi = np.asarray(lo), np.asarray(hi)
    unit, weight, _ = stencil(len(lo))
    pieces = slabs(lo, hi, gap, layout)
    span = hi - lo
    points = np.empty((len(pieces), *unit.shape))
    weights = np.empty((len(pieces), len(weight)))
    if not pieces:
        return points, weights
    points[:] = lo + span * unit
    if len(lo) == 2:
        weights[:] = weight * span[0] * span[1]
        return points, weights

    outer, inner = (2, 0) if layout == 1 else (0, 2)
    for i, (a, b) in enumerate(pieces):
        z = points[i, :, outer] = a + (b - a) * unit[:, outer]
        if layout == 1:
            base = lo[0]
            width = np.minimum(hi[0], z - gap) - base
        else:
            base = np.maximum(lo[2], z + gap)
            width = hi[2] - base
        points[i, :, inner] = base + width * unit[:, inner]
        weights[i] = weight * width * (b - a) * span[1] * span[3]
    return points, weights


def validate_mesh(regions, bounds, gap, layout):
    """Check physical volumes for both cubature rules before the first score."""
    totals = []
    truth = []
    for side, cells in enumerate(regions):
        lo, hi = bounds.T.copy()
        if len(regions) == 2:
            if side:
                lo[2] = CUT
            else:
                hi[2] = CUT
        truth.append(volumes(lo[None], hi[None], gap)[0])
        values = np.array([rules(a, b, gap, layout)[1].sum(axis=0) for a, b in cells])
        totals.append([values[:, :-1].sum(), values[:, -1].sum()])
    expected = np.r_[truth, sum(truth)][:, None]
    actual = np.vstack([totals, np.sum(totals, axis=0)])
    return float(np.max(np.abs(actual / expected - 1)))
