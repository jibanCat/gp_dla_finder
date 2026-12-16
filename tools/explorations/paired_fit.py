"""Exploratory fixed-count posterior for paired, normalized mock spectra."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.linalg import lapack
from scipy.stats import qmc

from gp_dla_finder.gp.likelihood import log_mvnpdf_low_rank
from gp_dla_finder.voigt import (
    lsf_kernel,
    multi_absorber_transmission,
    voigt_absorption,
)

SEED = 2026121355
PILOT_POWER = 11
SCALES = (0.10, 0.20)


def feasible(theta, bounds, gap):
    if len(theta) != len(bounds):
        return False
    for i in range(0, len(theta), 2):
        if not bounds[i, 0] <= theta[i] < bounds[i, 1]:
            return False
        if not bounds[i + 1, 0] <= theta[i + 1] <= bounds[i + 1, 1]:
            return False
        if i and theta[i] - theta[i - 2] < gap:
            return False
    return True


class Score:
    """Evaluate a normalized-pixel GP at supplied count and component windows.

    Cache intrinsic screens, never the product or convolved transmission.
    The reference path uses the package implementation without caching.
    """

    def __init__(
        self,
        model,
        flux,
        snr,
        bounds,
        prior,
        *,
        continuum=False,
        mask=None,
        reference=False,
    ):
        self.cfg, self.pixels, self.gp = model
        self.bounds = np.asarray(bounds)
        self.gap = self.cfg.min_z_separation
        self.continuum = continuum
        self.reference = reference
        if mask is None:
            mask = np.ones(len(self.gp.mean), dtype=bool)
        mask = np.asarray(mask, dtype=bool)
        if (
            mask.shape != self.gp.mean.shape
            or not mask.any()
            or np.shape(flux) != mask.shape
            or not np.isfinite(snr)
            or snr <= 0
        ):
            raise ValueError("Invalid input dimensions, mask or S/N")
        self.keep = self.pixels.mask_in_window.copy()
        self.keep[self.keep] = mask
        self.all_kept = self.keep.all()
        self.y = np.asarray(flux)[mask]
        self.m = self.gp.mean[mask]
        self.w = self.gp.absorption_variance[mask]
        self.f = np.ascontiguousarray(self.gp.factor[mask])
        self.v = 1.0 / (snr * snr)
        self.eye = np.eye(self.f.shape[1])
        self.constant = len(self.y) * np.log(2 * np.pi)
        self.kernel = lsf_kernel(self.cfg.lsf_kernel)
        self.calls = 0
        self.logpdf = lru_cache(maxsize=128)(prior.logpdf)
        self.screen = lru_cache(maxsize=32)(self._screen)

    def _screen(self, z, h):
        return voigt_absorption(
            self.pixels.padded_wavelength,
            np.power(10.0, h),
            z,
            self.cfg.num_lines,
            broadening=False,
            include_lyman_limit=self.continuum,
        )

    def transmission(self, theta):
        if self.reference:
            t = multi_absorber_transmission(
                self.pixels.padded_wavelength,
                np.power(10.0, theta[1::2]),
                theta[::2],
                self.cfg.num_lines,
                kernel=self.cfg.lsf_kernel,
                convolution="joint",
                include_lyman_limit=self.continuum,
            )
        else:
            total = self.screen(theta[0], theta[1])
            for i in range(2, len(theta), 2):
                total = total * self.screen(theta[i], theta[i + 1])
            t = np.convolve(total, self.kernel, "valid")
        return t if self.all_kept else t[self.keep]

    def loglike(self, theta):
        """Same Woodbury Gaussian as log_mvnpdf_low_rank, contracting y first."""
        t = self.transmission(theta)
        self.calls += 1
        t2 = t * t
        d = self.w * t2 + self.v
        if self.reference:
            return float(
                log_mvnpdf_low_rank(self.y, self.m * t, self.f * t[:, None], d)
            )
        r = self.y - self.m * t
        weighted = r / d
        b = self.eye + self.f.T @ (self.f * (t2 / d)[:, None])
        q = self.f.T @ (t * weighted)
        chol, sol, info = lapack.dposv(b, q, lower=True)
        if info:
            raise ArithmeticError(f"Failed GP Cholesky: {info}")
        logdet = np.log(d).sum() + 2 * np.log(chol.diagonal()).sum()
        return float(-0.5 * (r @ weighted - q @ sol + logdet + self.constant))

    def __call__(self, theta):
        if not feasible(theta, self.bounds, self.gap):
            return -np.inf
        score = self.loglike(theta) + sum(self.logpdf(h) for h in theta[1::2])
        if not np.isfinite(score):
            raise ArithmeticError("Non-finite score in support")
        return float(score)


def step(theta, score, j, pair, logu, objective):
    """One attempted update. The joint posterior score is part of the state."""
    candidate = theta.copy()
    candidate[2 * j : 2 * j + 2] = pair
    value = objective(candidate)
    if logu < value - score:
        return candidate, value, True
    return theta, score, False


def phase(theta, score, sd, objective, rng, n, warmup=False):
    k = len(theta) // 2
    lo = objective.bounds[:, 0].reshape(k, 2)
    span = np.ptp(objective.bounds, axis=1).reshape(k, 2)
    tried = np.zeros(k, dtype=int)
    accepted = tried.copy()
    batch = tried.copy()
    big = tried.copy()
    big_accepted = tried.copy()
    draws = None if warmup else np.empty((n, 2 * k))
    calls = objective.calls
    # Generate a fixed-size block at a time. Retained prefixes are reproducible
    # when the run is extended from a stored state at a block boundary.
    if n <= 0 or n % 50:
        raise ValueError("Use positive multiples of 50 sweeps")
    for start in range(0, n, 50):
        jumps = rng.standard_normal((50, k, 2)) * sd
        whole = rng.random((50, k)) < 0.05
        wide = lo + rng.random((50, k, 2)) * span
        logu = np.log1p(-rng.random((50, k)))
        big += whole.sum(axis=0)
        for r in range(50):
            for j in reversed(range(k)):
                global_move = whole[r, j]
                pair = (
                    wide[r, j]
                    if global_move
                    else theta[2 * j : 2 * j + 2] + jumps[r, j]
                )
                theta, score, ok = step(theta, score, j, pair, logu[r, j], objective)
                if ok:
                    batch[j] += 1
                    if global_move:
                        big_accepted[j] += 1
            if not warmup:
                draws[start + r] = theta
        if warmup:
            sd *= np.exp(np.clip(batch / 50 - 0.30, -0.25, 0.25))[:, None]
        accepted += batch
        batch.fill(0)
        tried += 50
    stats = {
        "calls": objective.calls - calls,
        "attempts": tried.tolist(),
        "accepted": accepted.tolist(),
        "whole": big.tolist(),
        "whole_accepted": big_accepted.tolist(),
    }
    return theta, score, draws, stats


def fit(objective, seed, draws=4000, warmup=2000, chains=4):
    """Blind refit, with a Sobol pilot for one chain and dispersed others."""
    start = perf_counter()
    bounds = objective.bounds
    k = len(bounds) // 2
    lo = bounds[:, 0]
    span = np.ptp(bounds, axis=1)
    sobol = qmc.Sobol(2 * k, scramble=True, seed=np.random.default_rng([*seed, 0]))
    points = lo + span * sobol.random_base2(PILOT_POWER)
    scores = np.array([objective(x) for x in points])
    if not np.isfinite(scores).any():
        raise ArithmeticError("No feasible pilot")
    best = int(np.argmax(scores))
    pilot = points[best]
    metadata = dict(
        pilot=pilot.tolist(),
        pilot_score=float(scores[best]),
        pilot_seconds=perf_counter() - start,
        pilot_calls=objective.calls,
        chain_records=[],
        seed=seed,
        order=list(reversed(range(k))),
    )
    keep = []
    for c in range(chains):
        rng = np.random.default_rng([*seed, c + 1])
        if c:
            while True:
                theta = lo + span * rng.random(2 * k)
                if feasible(theta, bounds, objective.gap):
                    break
            value = objective(theta)
        else:
            theta = pilot.copy()
            value = float(scores[best])
        initial = theta.tolist()
        sd = span.reshape(k, 2) * np.array(SCALES)
        theta, value, _, w = phase(theta, value, sd, objective, rng, warmup, True)
        _, vs, chain, s = phase(theta, value, sd, objective, rng, draws)
        keep.append(chain)
        metadata["chain_records"].append(
            dict(
                initial=initial,
                sd=sd.tolist(),
                warmup=w,
                production=s,
                last_score=vs,
                rng_state=rng.bit_generator.state,
            )
        )
    metadata["fit_seconds"] = perf_counter() - start
    metadata["calls"] = objective.calls
    return np.stack(keep), metadata
