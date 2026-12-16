"""Registered reference stability checks for the PR #5 fixed-count refits."""

import numpy as np

CHECKPOINTS = {(i, p) for i in (1, 2) for p in (25, 50, 100)}
COORDINATES = ("z1", "h1", "z2", "h2")
PERCENTILES = ("Q16", "Q50", "Q84")
GEOMETRY_LIMIT = 1e-10
SCORE_LIMIT = 1e-7


def _column(rows, key, shape=()):
    values = np.asarray([row[key] for row in rows])
    if (
        values.shape != (len(rows), *shape)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Invalid {key}")
    return values.astype(float)


def _evaluate(rows, focal):
    labels = [(r["layout"], r["percent"]) for r in rows]
    if len(labels) != len(CHECKPOINTS) or set(labels) != CHECKPOINTS:
        raise ValueError("Need one complete partition at each of six checkpoints")

    # Work in log space. Even finite positive masses may underflow if exponentiated.
    total = _column(rows, "log_mass")
    regions = _column(rows, "log_regions", (2 if focal else 1,))
    lower_range = None
    if focal:
        lower = _column(rows, "lower")
        if np.any((lower <= 0) | (lower >= 1)):
            raise ValueError("Missing positive mass on one side of the split")
        lower_range = float(np.ptp(lower))

    geometry = _column(rows, "geometry_error")
    checks = [
        r for r in rows if r["percent"] == 100 or r.get("score_error") is not None
    ]
    scores = _column(checks, "score_error")
    if min(geometry.min(), scores.min()) < 0:
        raise ValueError("Expected absolute score and geometry errors")

    d = len(rows[0]["node"])
    if d not in (2, 4) or (focal and d != 4):
        raise ValueError("Wrong number of coordinates")
    # Pool both readouts and every checkpoint before computing any range.
    q = np.concatenate([_column(rows, k, (d, 3)) for k in ("node", "volume")])
    widths = (q[:, :, 2] - q[:, :, 0]).min(axis=0)
    if (np.diff(q, axis=2) < 0).any() or (widths <= 0).any():
        raise ValueError("Unordered quantiles or nonpositive central width")
    spans = np.ptp(q, axis=0)
    ratios = spans / widths[:, None]

    failures = []
    if geometry.max() > GEOMETRY_LIMIT:
        failures.append("geometry_error")
    if scores.max() > SCORE_LIMIT:
        failures.append("score_error")
    integrity_failure = bool(failures)
    if np.ptp(total) > 0.01:
        failures.append("log_mass")
    region_ranges = np.ptp(regions, axis=0)
    if focal:
        for name, span in zip(("A", "B"), region_ranges, strict=True):
            if span > 0.01:
                failures.append(f"log_region_{name}")
        if lower_range > 0.002:
            failures.append("lower_probability")
    for axis, level in np.argwhere(ratios > 0.025):
        failures.append(f"{COORDINATES[axis]}.{PERCENTILES[level]}")

    return {
        "complete": True,
        "passed": not failures,
        "failures": failures,
        "stop_study": integrity_failure or bool(focal and failures),
        "log_mass_range": float(np.ptp(total)),
        "log_region_ranges": region_ranges.tolist(),
        "lower_range": lower_range,
        "minimum_widths": widths.tolist(),
        "quantile_ranges": spans.tolist(),
        "width_ratios": ratios.tolist(),
        "max_geometry_error": float(geometry.max()),
        "max_score_error": float(scores.max()),
    }


def decide(rows, focal=True):
    """Apply Gate R to unrounded snapshots. Morphology is assessed separately.

    A control that lacks a stable reference is excluded from sampler rankings.
    The caller must stop immediately on any data, geometry or score mismatch,
    including those encountered before the final snapshot can be produced.
    """
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _evaluate(rows, focal)
    except (ArithmeticError, IndexError, KeyError, TypeError, ValueError) as exc:
        return {
            "complete": False,
            "passed": False,
            "failures": [f"Incomplete or invalid reference: {exc}"],
            "stop_study": bool(focal),
        }
