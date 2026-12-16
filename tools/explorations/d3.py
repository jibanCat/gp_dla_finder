"""Independent integration of the two redshift regions in M2-0001-S20.

See D3-protocol.md. No parameter inference from the generating labels.
"""

from itertools import product

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln, logsumexp, softmax
from scipy.stats import multivariate_t

SPLIT = 3.25
DF = 5
PROB = (0.1, 0.45, 0.45)
LIMITS = {8192: (400, 100), 32768: (1600, 400)}
JOBS = tuple(product(range(2), LIMITS, range(3)))


def freeze(draws, bounds):
    """Fit both proposal components once. Use every retained joint state."""
    states = draws.reshape(-1, 4)
    unit = (states - bounds[:, 0]) / np.ptp(bounds, axis=1)
    if not np.all((unit >= 0) & (unit <= 1)):
        raise ValueError("Pilot outside the unit cube")
    low = states[:, 2] <= SPLIT
    if not low.any() or low.all():
        raise ValueError("Missing pilot group")
    means, scales = [], []
    for group in (unit[low], unit[~low]):
        mean = group.mean(axis=0)
        centered = group - mean
        means.append(mean)
        scales.append(2 * (centered.T @ centered / len(group)) + 1e-8 * np.eye(4))
    return np.stack(means), np.stack(scales)


def inside_cube(u):
    return np.all((u >= 0) & (u <= 1), axis=1)


def sample(means, scales, seed, n):
    """One independent mixture choice per proposal. Never truncate t draws."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(3, size=n, p=PROB)
    u = np.empty((n, 4))
    u[labels == 0] = rng.random((np.count_nonzero(labels == 0), 4))
    for i in range(2):
        mask = labels == i + 1
        m = np.count_nonzero(mask)
        z = rng.standard_normal((m, 4)) @ np.linalg.cholesky(scales[i]).T
        u[mask] = means[i] + z / np.sqrt(rng.chisquare(DF, (m, 1)) / DF)
    if not np.isfinite(u).all():
        raise ArithmeticError("Nonfinite proposal")
    return u, labels


def log_density(u, means, scales):
    """Normalized density on R^4. Both t terms contribute at every point."""
    terms = [np.where(inside_cube(u), np.log(PROB[0]), -np.inf)]
    for j in range(2):
        terms.append(
            np.log(PROB[j + 1]) + multivariate_t.logpdf(u, means[j], scales[j], df=DF)
        )
    return logsumexp(np.stack(terms), axis=0)


def control_log_density(u, means, scales):
    """Separate Cholesky calculation of the full mixture for the audit."""
    d = u.shape[1]
    power = (d + DF) / 2
    constant = gammaln(power) - gammaln(DF / 2) - d / 2 * np.log(DF * np.pi)
    value = np.where(inside_cube(u), np.log(0.10), -np.inf)
    for mean, scale in zip(means, scales, strict=True):
        factor = np.linalg.cholesky(scale)
        t = solve_triangular(factor, (u - mean).T, lower=True)
        log_t = constant - np.log(np.diag(factor)).sum()
        log_t -= power * np.log1p(np.sum(t**2, axis=0) / DF)
        value = np.logaddexp(value, np.log(0.45) + log_t)
    return value


def concentration(logw):
    """Normalize within the supplied set, including for a low-mass side."""
    w = softmax(logw)
    strongest = np.sort(w)[-10:]
    return dict(
        ess=float(1 / (w @ w)),
        top1=float(strongest[-1]),
        top10=float(strongest.sum()),
    )


def marginal_quantiles(theta, logw):
    weights = softmax(logw)
    result = []
    for x in theta.T:
        order = x.argsort()
        cdf = weights[order].cumsum()
        result.append(x[order[np.searchsorted(cdf, [0.16, 0.50, 0.84])]].tolist())
    return result


def summarize(theta, logpost, logq):
    """Report probabilities of realized regions and joint-sample marginals."""
    if not (np.isfinite(theta).all() and np.isfinite(logq).all()):
        raise ArithmeticError("Unexpected nonfinite coordinates or density")
    if np.isnan(logpost).any() or np.isposinf(logpost).any():
        raise ArithmeticError("Invalid target score")
    logw = logpost - logq
    low = theta[:, 2] <= SPLIT
    sides = (logw[low], logw[~low])
    if any(not np.isfinite(x).any() for x in sides):
        raise ArithmeticError("Missing positive side weight")
    probs = softmax([logsumexp(x) for x in sides])
    if not (probs > 0).all():
        raise ArithmeticError("Underflow in side mass")
    q = np.array(marginal_quantiles(theta, logw))
    if np.any(q[:, 2] <= q[:, 0]):
        raise ArithmeticError("Nonpositive marginal width")
    return {
        "probability": probs.tolist(),
        "global": concentration(logw),
        "lower": concentration(sides[0]),
        "upper": concentration(sides[1]),
        "quantiles": q.tolist(),
    }


def controls(reference, theta, logpost, logq, independent):
    """Compare scores on predetermined probes and densities at every point."""
    good = np.flatnonzero(np.isfinite(logpost))
    low = theta[good, 2] <= SPLIT
    top = []
    for side in (good[low], good[~low]):
        if len(side):
            top.append(side[np.argmax(logpost[side] - logq[side])])
    indices = np.unique([*good[:8], *top]).astype(int)
    errors = [abs(reference(theta[i]) - logpost[i]) for i in indices]
    if (
        not errors
        or not np.all(np.isfinite(errors))
        or not np.isfinite(independent).all()
    ):
        raise ArithmeticError("Unavailable numerical controls")
    return dict(
        score_probes=indices.tolist(),
        max_score_error=float(max(errors)),
        max_logq_error=float(np.max(abs(independent - logq))),
    )


def failures(row):
    """Statistical screen for a numerically complete batch."""
    reasons = []
    floors = LIMITS[row["n"]]
    for group in ("global", "lower", "upper"):
        floor, cap = (floors[0], 0.01) if group == "global" else (floors[1], 0.02)
        for metric, bad in (
            ("ess", row[group]["ess"] < floor),
            ("top1", row[group]["top1"] > cap),
            ("top10", row[group]["top10"] > 5 * cap),
        ):
            if bad:
                reasons.append(f"{group}.{metric}")
    return reasons


def assess(batches):
    """All pre-specified jobs must be accounted for, including failures."""
    ids = {(r["index"], r["n"], r["repeat"]) for r in batches}
    if (
        len(batches) != len(JOBS)
        or ids != set(JOBS)
        or not all(r["valid"] for r in batches)
    ):
        return dict(decision="INCONCLUSIVE")
    low = [r["probability"][0] for r in batches]
    large = [r["probability"][0] for r in batches if r["n"] == 32768]
    q = np.array([r["quantiles"] for r in batches])
    widths = (q[:, :, 2] - q[:, :, 0]).min(axis=0)
    shifts = np.ptp(q, axis=0) / widths[:, None]
    failed = []
    if np.ptp(low) > 0.05:
        failed.append("probability_all")
    if np.ptp(large) > 0.03:
        failed.append("probability_large")
    if shifts.max() > 0.10:
        failed.append("quantile_range")
    if any(r["failures"] for r in batches):
        failed.append("batch_checks")
    return dict(
        decision="FAIL" if failed else "PASS",
        failed_checks=failed,
        probability_range=float(np.ptp(low)),
        large_range=float(np.ptp(large)),
        narrowest_widths=widths.tolist(),
        relative_ranges=shifts.tolist(),
    )
