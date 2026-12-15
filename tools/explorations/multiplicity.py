"""Compare sampling methods against an enumerable conditional two-absorber score."""

from __future__ import annotations

import argparse

import numpy as np
from scipy.special import logsumexp
from scipy.stats import qmc

from gp_dla_finder.gp.likelihood import log_mvnpdf_low_rank
from gp_dla_finder.voigt import lsf_kernel, voigt_absorption

GRID_Z = np.linspace(3.0, 3.125, 32)
GRID_LOG_NHI = np.linspace(19.8, 21.2, 8)
COUNT_PRIOR = np.array([0.75, 0.20, 0.05])
MIN_DZ = 3000.0 / 299792.458
NOISE_SIGMA = 0.19
BUDGETS = (256, 1024, 4096)
METHODS = ("iid", "sobol", "mixture-sobol", "partner-strata", "fresh-grid")
CASES = {
    "empty": [],
    "one": [(3.035, 20.65)],
    "boundary": [(3.035, 20.65), (3.0577, 20.30)],
    "two": [(3.035, 20.65), (3.094, 20.50)],
}


def intrinsic(wave, z, log_nhi):
    return voigt_absorption(wave, 10**log_nhi, z, num_lines=1, broadening=False)


def make_problem(redshift_grid, *, absorber_sets=None, flux_seeds=None):
    """Use shared seed 701 by default or one independent seed per injection."""
    padded = 4950.0 * 10 ** (np.arange(-124, 125) * 1e-4)
    kernel = lsf_kernel("desi-r3000-7tap")
    n_pixel = len(padded) - len(kernel) + 1
    x = np.linspace(-1, 1, n_pixel)
    mean = 0.93 + 0.04 * np.cos(3 * x)
    factor = 0.10 * (1 + 0.5 * x)
    fluxes = []
    if absorber_sets is None:
        absorber_sets = CASES.values()
    absorber_sets = tuple(absorber_sets)
    if flux_seeds is None:
        flux_seeds = [701] * len(absorber_sets)
    for absorbers, seed in zip(absorber_sets, flux_seeds, strict=True):
        rng = np.random.default_rng(seed)
        continuum = mean + factor * rng.normal()
        noise = NOISE_SIGMA * rng.normal(size=n_pixel)
        transmission = np.ones_like(padded)
        for z, column in absorbers:
            transmission *= intrinsic(padded, z, column)
        fluxes.append(continuum * np.convolve(transmission, kernel, "valid") + noise)

    z_values = np.repeat(redshift_grid, len(GRID_LOG_NHI))
    raw = np.array(
        [intrinsic(padded, z, n) for z in redshift_grid for n in GRID_LOG_NHI]
    )
    return np.array(fluxes), mean, factor, z_values, raw, kernel


def score_profiles(fluxes, mean, factor, profiles):
    """Rank-one Gaussian marginal log likelihood, batched over profiles and spectra."""
    variance = NOISE_SIGMA**2
    residual = fluxes[:, None, :] - mean * profiles
    loading = factor * profiles
    denom = 1.0 + np.sum(loading**2, axis=-1) / variance
    chi2 = np.sum(residual**2, axis=-1) / variance
    chi2 -= np.sum(residual * loading, axis=-1) ** 2 / (variance**2 * denom)
    log_det = mean.size * np.log(2 * np.pi * variance) + np.log(denom)
    return -0.5 * (chi2 + log_det)


def likelihood_tables(redshift_grid=GRID_Z):
    """Materialize the oracle once so every estimator sees identical likelihoods."""
    flux, mean, factor, zs, raw, kernel = make_problem(redshift_grid)
    valid = np.abs(zs[:, None] - zs) >= MIN_DZ
    broadened = np.array([np.convolve(t, kernel, "valid") for t in raw])
    log0 = score_profiles(flux, mean, factor, np.ones((1, mean.size)))[:, 0]
    log1 = score_profiles(flux, mean, factor, broadened)
    log2 = np.full((len(flux), len(zs), len(zs)), -np.inf)
    for i, t in enumerate(raw):
        partners = np.flatnonzero(valid[i] & (np.arange(len(zs)) < i))
        if partners.size:
            pair = np.array(
                [np.convolve(t * raw[j], kernel, "valid") for j in partners]
            )
            values = score_profiles(flux, mean, factor, pair)
            log2[:, i, partners] = values
            log2[:, partners, i] = values

    # Cross-check the batched formula against the package for all three counts.
    pair = np.convolve(raw[0] * raw[-1], kernel, "valid")
    for t, saved in [
        (np.ones_like(mean), log0),
        (broadened[0], log1[:, 0]),
        (pair, log2[:, 0, -1]),
    ]:
        expected = [
            log_mvnpdf_low_rank(
                y, mean * t, (factor * t)[:, None], np.full_like(mean, NOISE_SIGMA**2)
            )
            for y in flux
        ]
        np.testing.assert_allclose(saved, expected, rtol=0, atol=1e-9)
    return log0, log1, log2, valid


def reference(null, singles, pairs, valid):
    """Integrate the conditional score exactly over ordered pairs on this grid."""
    n = len(singles)
    log_weight = singles - logsumexp(singles)
    log_pair_weight = log_weight[:, None] - np.log(n)
    log_mass = logsumexp(np.where(valid, log_pair_weight, -np.inf))
    log_z2 = logsumexp(pairs + log_pair_weight) - log_mass - np.log(n)
    return np.array([null, logsumexp(singles) - np.log(n), log_z2]), log_weight


def draw_indices(method, budget, n, cdf, rng):
    if method == "fresh-grid":
        # The baseline visits each fresh atom once per pass, as in the M2 rung.
        return np.searchsorted(cdf, rng.random(budget), side="right"), np.tile(
            np.arange(n), budget // n
        )
    if method == "partner-strata":
        # Integrate the fresh absorber exactly for each stratified partner draw.
        strata = budget // n
        u = (np.arange(strata) + rng.random(strata)) / strata
        partner = np.repeat(np.searchsorted(cdf, u, side="right"), n)
        return partner, np.tile(np.arange(n), strata)
    if method in ("sobol", "mixture-sobol"):
        seed = int(rng.integers(0, 2**32 - 1))
        points = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(
            budget.bit_length() - 1
        )
    else:
        points = rng.random((budget, 2))
    return np.searchsorted(cdf, points[:, 0], side="right"), (points[:, 1] * n).astype(
        int
    )


def benchmark(null, singles, pairs, valid, repeats):
    n = len(singles)
    log_z, log_weight = reference(null, singles, pairs, valid)
    joint = log_z + np.log(COUNT_PRIOR)
    winner = np.argmax(joint)
    margin = np.sort(joint)[-1] - np.sort(joint)[-2]
    weight = np.exp(log_weight)
    n_eff = 1.0 / np.sum(np.exp(2 * log_weight))
    row_totals = logsumexp(pairs, axis=1) + log_weight
    largest = np.argmax(row_totals)
    share = np.exp(row_totals[largest] - logsumexp(row_totals))
    print(
        f"  exact logZ {log_z.round(3)}  M{winner}  margin {margin:.3f}"
        f"  M1 ESS {n_eff:.1f}"
    )
    print(
        f"  leading M2 partner: M1 weight {weight[largest]:.5g},"
        f" M2 numerator share {share:.5g}"
    )
    print(
        "  method        proposals  mean-valid  mean-unique"
        "  median-|err|  p90-|err|  winner-diffs"
    )
    for budget in BUDGETS:
        for m, method in enumerate(METHODS):
            proposal = 0.5 * weight + 0.5 / n if method == "mixture-sobol" else weight
            cdf = np.cumsum(proposal)
            cdf /= cdf[-1]
            log_ratio = (
                log_weight - np.log(proposal)
                if method == "mixture-sobol"
                else np.zeros(n)
            )
            errors, evaluations, unique, disagreements = [], [], [], 0
            for rep in range(repeats):
                rng = np.random.default_rng([1832, m, budget, rep])
                i, j = draw_indices(method, budget, n, cdf, rng)
                scores = pairs[i, j]
                allowed = np.isfinite(scores)
                if not allowed.any():
                    raise RuntimeError("all proposals rejected")
                correction = log_ratio[i[allowed]]
                estimate = (
                    logsumexp(scores[allowed] + correction)
                    - logsumexp(correction)
                    - np.log(n)
                )
                estimated_joint = joint.copy()
                estimated_joint[2] = estimate + np.log(COUNT_PRIOR[2])
                errors.append(abs(estimate - log_z[2]))
                disagreements += int(np.argmax(estimated_joint) != winner)
                evaluations.append(allowed.sum())
                keys = np.minimum(i, j) * n + np.maximum(i, j)
                unique.append(np.unique(keys[allowed]).size)
            median, p90 = np.percentile(errors, [50, 90])
            print(
                f"  {method:<14}{budget:>6}{np.mean(evaluations):>11.1f}"
                f"{np.mean(unique):>13.1f}{median:>14.3f}{p90:>11.3f}{disagreements:>8}/{repeats}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats", type=int, default=64, help="independent draws per estimate"
    )
    parser.add_argument(
        "--grid-sensitivity",
        action="store_true",
        help="also enumerate a different redshift discretization",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    log0, log1, log2, valid = likelihood_tables()
    for case, a, b, c in zip(CASES, log0, log1, log2, strict=True):
        print(case)
        benchmark(a, b, c, valid, args.repeats)
    if args.grid_sensitivity:
        edges = np.linspace(GRID_Z[0], GRID_Z[-1], len(GRID_Z) + 1)
        midpoint = (edges[1:] + edges[:-1]) / 2
        log0, log1, log2, valid = likelihood_tables(midpoint)
        print("Midpoint redshifts: exact discrete target sensitivity")
        for case, a, b, c in zip(CASES, log0, log1, log2, strict=True):
            log_z, _ = reference(a, b, c, valid)
            joint = log_z + np.log(COUNT_PRIOR)
            margin = np.sort(joint)[-1] - np.sort(joint)[-2]
            print(f"  {case}: M{np.argmax(joint)}, margin {margin:.3f}")


if __name__ == "__main__":
    main()
