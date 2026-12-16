"""Compare three proposals at 1,024 distinct M2 evaluations on two fixed fluxes."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from multiplicity import (
    CASES,
    COUNT_PRIOR,
    GRID_Z,
    MIN_DZ,
    make_problem,
    score_profiles,
)
from proposal_design import PairDesign
from scipy.special import logsumexp

SPECTRA = {
    "near tie": [(3.035, 20.65), (3.0500, 20.30)],
    "separated": CASES["two"],
}
METHODS = ("uniform", "m1", "adaptive")
BUDGET = 1024
REPEATS = 32


@dataclass
class CaseResults:
    """Oracle scores, per-method errors and misses, and adaptive pilot hits by seed."""

    log_pair_likelihoods: np.ndarray
    exact_log_odds: float
    errors: np.ndarray
    misses: np.ndarray
    adaptive_pilot_hits: np.ndarray


def dominant_pairs(log_scores):
    """Mark the smallest set contributing at least 90% of the uniform pair sum."""
    order = np.argsort(-log_scores, kind="stable")
    mass = np.exp(log_scores[order] - logsumexp(log_scores))
    size = np.searchsorted(np.cumsum(mass), 0.9) + 1
    dominant = np.zeros(log_scores.size, dtype=bool)
    dominant[order[:size]] = True
    return dominant, mass[0]


def run_case(case_id, case, log_null, singles, z, left, right, oracle, live_scores):
    log_z1 = logsumexp(singles) - np.log(singles.size)
    log_z2 = logsumexp(oracle) - np.log(oracle.size)
    shift = np.log(COUNT_PRIOR[2] / COUNT_PRIOR[1]) - log_z1
    gap = log_z2 + shift
    dominant, peak = dominant_pairs(oracle)
    print(f"\n{case}: logZ0={log_null:.6f} logZ1={log_z1:.6f} logZ2={log_z2:.6f}")
    print(
        f"  M2-M1 log joint={gap:+.6f}  D90 size={dominant.sum()}  top share={peak:.6f}"
    )
    design = PairDesign(singles, z, left, right)
    all_errors = np.empty((len(METHODS), REPEATS))
    misses = np.empty((len(METHODS), REPEATS), dtype=bool)
    adaptive_pilot_hits = np.zeros(REPEATS, dtype=bool)
    print(
        "method       mean-err  median-|err|  p90-|err|  flips  D90-misses  "
        "median-max-weighted-share  estimated-gap-range"
    )
    for method_id, method in enumerate(METHODS):
        estimates, peaks = [], []
        for rep in range(REPEATS):
            seed = [6061, case_id, method_id, rep]
            paid = []

            def lookup(ids, paid=paid):
                paid.append(ids.copy())
                return oracle[ids]

            estimate, ids, peak_fraction = design.run(
                method, np.random.default_rng(seed), lookup, budget=BUDGET
            )
            charged = np.concatenate(paid)
            if charged.size != BUDGET or np.unique(charged).size != BUDGET:
                raise AssertionError("pair charge does not match the agreed budget")
            np.testing.assert_array_equal(charged, ids)
            if rep == 0:
                # Time a fresh design with actual spectral evaluations, excluding
                # common M0/M1 preparation and all oracle work.
                start = perf_counter()
                cold = PairDesign(singles, z, left, right)
                live, live_ids, live_peak = cold.run(
                    method, np.random.default_rng(seed), live_scores, budget=BUDGET
                )
                elapsed = perf_counter() - start
                np.testing.assert_array_equal(live_ids, ids)
                np.testing.assert_allclose(
                    [live, live_peak], [estimate, peak_fraction], rtol=0, atol=1e-9
                )
            estimates.append(estimate)
            misses[method_id, rep] = not np.any(dominant[ids])
            if method == "adaptive":
                adaptive_pilot_hits[rep] = np.any(dominant[paid[0]])
            peaks.append(peak_fraction)
        errors = np.array(estimates) - log_z2
        all_errors[method_id] = errors
        gaps = np.array(estimates) + shift
        median, p90 = np.percentile(abs(errors), [50, 90])
        flips = np.count_nonzero((gaps > 0) != (gap > 0))
        print(
            f"{method:10s} {errors.mean():+8.3f} {median:13.3f} {p90:10.3f}"
            f" {flips:3}/{REPEATS} {misses[method_id].sum():5}/{REPEATS}"
            f" {np.median(peaks):22.5f}"
            f"  [{gaps.min():+.3f}, {gaps.max():+.3f}]"
        )
        print(f"  first seed, on demand: {elapsed:.4f} s")
    return CaseResults(oracle, gap, all_errors, misses, adaptive_pilot_hits)


class PilotGrid:
    """Shared toy fluxes, single-absorber fits and exact pair likelihood service."""

    def __init__(self, *, flux_seeds=None, absorber_sets=None):
        if absorber_sets is None:
            absorber_sets = SPECTRA.values()
        self.fluxes, self.mean, self.factor, self.z, self.raw, self.kernel = (
            make_problem(GRID_Z, absorber_sets=absorber_sets, flux_seeds=flux_seeds)
        )
        self.left, self.right = np.nonzero(self.z[None, :] - self.z[:, None] >= MIN_DZ)
        self.singles = np.array(
            [np.convolve(t, self.kernel, "valid") for t in self.raw]
        )
        self.log_null = score_profiles(
            self.fluxes, self.mean, self.factor, np.ones((1, self.mean.size))
        )[:, 0]
        self.log_one = score_profiles(self.fluxes, self.mean, self.factor, self.singles)

    def pair_scores(self, ids, flux):
        """Evaluate exactly the listed pairs on one or more spectra."""
        profiles = np.array(
            [
                np.convolve(self.raw[i] * self.raw[j], self.kernel, "valid")
                for i, j in zip(self.left[ids], self.right[ids], strict=True)
            ]
        )
        return score_profiles(flux, self.mean, self.factor, profiles)

    def enumerate_pairs(self):
        oracle = np.empty((len(self.fluxes), self.left.size))
        for start in range(0, self.left.size, 256):
            ids = np.arange(start, min(self.left.size, start + 256))
            oracle[:, ids] = self.pair_scores(ids, self.fluxes)
        return oracle


def main():
    """Run the fixed pilot and return the same diagnostics used by the figures."""
    grid = PilotGrid()
    oracle = grid.enumerate_pairs()
    print(f"{grid.left.size} admissible pairs per spectrum; {REPEATS} seeds per method")
    results = {}
    for k, name in enumerate(SPECTRA):

        def live_scores(ids, k=k):
            return grid.pair_scores(ids, grid.fluxes[k : k + 1])[0]

        results[name] = run_case(
            k,
            name,
            grid.log_null[k],
            grid.log_one[k],
            grid.z,
            grid.left,
            grid.right,
            oracle[k],
            live_scores,
        )
    return results


if __name__ == "__main__":
    main()
