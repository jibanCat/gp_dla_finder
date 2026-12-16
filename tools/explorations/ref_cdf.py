"""Read out a fixed PR5 quadrature partition without new likelihood calls."""

import numpy as np

LEVELS = np.array([0.16, 0.50, 0.84])
CUT = 3.25


def volumes(lo, hi, gap):
    """Physical cell volumes after clipping to the minimum M2 redshift gap."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if lo.shape != hi.shape or lo.ndim != 2 or lo.shape[1] not in (2, 4):
        raise ValueError("Expected matching M1 or M2 corner arrays")
    span = np.maximum(hi - lo, 0.0)
    if span.shape[1] == 2:
        return span[:, 0] * span[:, 1]

    # Integrate the available blue width along the red axis. In coordinates
    # relative to the lower red edge, the width rises from zero to the full
    # blue span on [start, end]. Outside this ramp it is constant.
    height = span[:, 2]
    start = lo[:, 0] - lo[:, 2] + gap
    end = hi[:, 0] - lo[:, 2] + gap
    a = np.clip(start, 0.0, height)
    b = np.clip(end, 0.0, height)
    ramp = (b - a) * ((a - start) + 0.5 * (b - a))
    area = ramp + (height - b) * span[:, 0]
    return np.where(span[:, 0] > 0, area * span[:, 1] * span[:, 3], 0.0)


def _weights(weights, size):
    w = np.asarray(weights, float)
    if w.shape != (size,) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Invalid quadrature weights")
    mass = w.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("No finite positive mass")
    return w / mass


def node_quantiles(points, weights):
    """Return one row per coordinate, first CDF crossing at each level."""
    points = np.asarray(points, float)
    w = _weights(weights, len(points))
    result = []
    for x in points.T:
        order = np.argsort(x, kind="stable")
        cumulative = np.cumsum(w[order])
        indices = np.searchsorted(cumulative, LEVELS * cumulative[-1], side="left")
        result.append(x[order[indices]])
    return np.array(result)


def _volume_quantiles(lo, hi, gap, mass, volume):
    # Cells straddling a cut need the same gap clipping as the original cells.
    # Log columns and the M1 redshift are unrestricted within a leaf.
    def cdf(x):
        full = upper <= x
        active = (~full) & (lower < x)
        if lo.shape[1] == 4 and j in (0, 2):
            top = hi[active].copy()
            top[:, j] = x
            fraction = volumes(lo[active], top, gap) / volume[active]
        else:
            a = lower[active]
            fraction = (x - a) / (upper[active] - a)
        return mass[full].sum() + np.sum(mass[active] * fraction)

    out = np.empty((lo.shape[1], len(LEVELS)))
    for j, (lower, upper) in enumerate(zip(lo.T, hi.T, strict=True)):
        for i, level in enumerate(LEVELS):
            left, right = lower.min(), upper.max()
            # Keep the first crossing even if the CDF has a flat segment.
            for _ in range(64):
                mid = left + 0.5 * (right - left)
                if mid == left or mid == right:
                    break
                if cdf(mid) >= level:
                    right = mid
                else:
                    left = mid
            out[j, i] = right
    return out


def _highest_peak(hist):
    """Leftmost bin of the highest interior local maximum, merging plateaus."""
    starts = np.r_[0, np.flatnonzero(np.diff(hist)) + 1]
    heights = hist[starts]
    ups = heights[1:-1] > heights[:-2]
    downs = heights[1:-1] > heights[2:]
    candidates = starts[1:-1][ups & downs]
    if not len(candidates):
        return None
    return int(candidates[np.argmax(hist[candidates])])


def _peak_record(readout, width, edges, split, masses):
    side = [masses[:split].sum(), masses[split:].sum()]
    left = _highest_peak(masses[:split])
    right = _highest_peak(masses[split:])
    if right is not None:
        right += split
    passed = (
        min(side) >= 0.05
        and left is not None
        and right is not None
        and max(masses[split - 1 : split + 1]) < 0.10 * min(masses[left], masses[right])
    )
    return {
        "readout": readout,
        "width": width,
        "edges": edges.tolist(),
        "masses": masses.tolist(),
        "side_mass": [float(x) for x in side],
        "peak_bins": [left, right],
        "pass": bool(passed),
    }


def _peaks(lo, hi, gap, mass, volume, red, node_mass):
    records = []
    for width in (0.0005, 0.00025):
        # Focal window endpoints are integer multiples of each width from CUT.
        split = round((CUT - lo[:, 2].min()) / width)
        count = round((hi[:, 2].max() - CUT) / width)
        edges = CUT + np.arange(-split, count + 1) * width
        if (
            split < 1
            or count < 1
            or not np.allclose(
                edges[[0, -1]], [lo[:, 2].min(), hi[:, 2].max()], rtol=0, atol=1e-14
            )
        ):
            raise ValueError("Unexpected focal redshift window")
        edges[0], edges[-1] = lo[:, 2].min(), hi[:, 2].max()
        # Right-closed intervals put equality at 3.25 on the lower side.
        bins = np.searchsorted(edges[1:], red, side="left")
        direct = np.bincount(bins, weights=node_mass, minlength=split + count)
        spread = np.empty(split + count)
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            # Compute bin masses directly to avoid cancellation in tail CDFs.
            active = (lo[:, 2] < b) & (hi[:, 2] > a)
            bot, top = lo[active].copy(), hi[active].copy()
            bot[:, 2] = np.maximum(bot[:, 2], a)
            top[:, 2] = np.minimum(top[:, 2], b)
            fraction = volumes(bot, top, gap) / volume[active]
            spread[i] = np.sum(mass[active] * fraction)
        for name, hist in (("node", direct), ("volume", spread)):
            if not np.isclose(hist.sum(), 1.0, rtol=1e-10, atol=0.0):
                raise ArithmeticError("Histogram lost quadrature mass")
            records.append(_peak_record(name, width, edges, split, hist))
    return records


def summary(lo, hi, gap, cell_weights, points, node_weights, focal):
    """Report both marginal CDF readouts and the focal morphology checks."""
    lo, hi, points = (np.asarray(x, float) for x in (lo, hi, points))
    volume = volumes(lo, hi, gap)
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError("Expected only feasible leaves of positive volume")
    mass = _weights(cell_weights, len(lo))
    if not np.isfinite(points).all() or points.shape[1] != lo.shape[1]:
        raise ValueError("Invalid quadrature nodes")
    peaks = []
    if focal:
        w = _weights(node_weights, len(points))
        peaks = _peaks(lo, hi, gap, mass, volume, points[:, 2], w)
    return {
        "node": node_quantiles(points, node_weights).tolist(),
        "volume": _volume_quantiles(lo, hi, gap, mass, volume).tolist(),
        "peaks": peaks,
    }
