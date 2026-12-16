"""Fixed-grid test of residual versus uniform partner selection at equal exact cost."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from multiplicity import COUNT_PRIOR, GRID_LOG_NHI, NOISE_SIGMA
from proposal_design import inclusion_probabilities, sample_distinct
from proposal_pilot import BUDGET, REPEATS, SPECTRA, PilotGrid, dominant_pairs
from scipy.special import logsumexp

ARMS = ("control", "residual")


@dataclass
class ArmResults:
    errors: np.ndarray
    hits: np.ndarray
    flips: np.ndarray
    peak_inclusion: float
    setup_seconds: float
    live_seconds: np.ndarray

    @property
    def p90(self):
        return np.percentile(abs(self.errors), 90)


@dataclass
class EndpointColumns:
    """Partner probabilities at the exact top pair's partner redshift."""

    anchor_redshift: float
    anchor_log_nhi: float
    partner_redshift: float
    partner_log_nhi: float
    column_probabilities: np.ndarray


@dataclass
class SpectrumResults:
    arms: dict[str, ArmResults]
    exact_log_odds: float
    exact_log_z2: float
    dominant_size: int
    peak_share: float
    endpoint_columns: list[EndpointColumns]


class ResidualTemplates:
    """Pixel decrements and their data-independent inner products on this grid."""

    def __init__(self, grid):
        self.decrements = grid.mean * (1 - grid.singles) / NOISE_SIGMA
        gram = self.decrements @ self.decrements.T
        self.overlap = gram[grid.left, grid.right]
        self.half_norm = 0.5 * gram.diagonal().copy()

    def conditional(self, grid, flux):
        # r_i = (flux - mean)/sigma + d_i. The overlap supplies d_i dot d_j.
        residual_null = (flux - grid.mean) / NOISE_SIGMA
        partner_term = -(self.decrements @ residual_null) - self.half_norm
        left, right = grid.left, grid.right
        logits = np.full((len(partner_term), len(partner_term)), -np.inf)
        logits[left, right] = partner_term[right] - self.overlap
        logits[right, left] = partner_term[left] - self.overlap
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def pair_proposal(grid, case_id, conditional=None):
    """Uniform pair defense plus the two anchor routes to each unordered pair."""
    singles = grid.log_one[case_id]
    anchor = 0.5 * np.exp(singles - logsumexp(singles)) + 0.5 / singles.size
    left, right = grid.left, grid.right
    if conditional is None:
        degree = np.bincount(np.concatenate((left, right)), minlength=singles.size)
        directed = anchor / degree
        guided = directed[left] + directed[right]
    else:
        guided = (
            anchor[left] * conditional[left, right]
            + anchor[right] * conditional[right, left]
        )
    return 0.20 / left.size + 0.80 * guided


def estimate(weights, seed, evaluate):
    """Draw before accessing the exact likelihood service; return log evidence."""
    ids, rho = sample_distinct(weights, BUDGET, np.random.default_rng(seed))
    scores = evaluate(ids)
    log_z = logsumexp(scores - np.log(rho)) - np.log(weights.size)
    return log_z, ids, scores


def run_spectrum(grid, templates, case_id, oracle):
    exact_log_z2 = logsumexp(oracle) - np.log(len(oracle))
    exact_log_z1 = logsumexp(grid.log_one[case_id]) - np.log(grid.z.size)
    exact_log_odds = (
        exact_log_z2 - exact_log_z1 + np.log(COUNT_PRIOR[2] / COUNT_PRIOR[1])
    )
    dominant, peak = dominant_pairs(oracle)

    def evaluate(ids):
        return grid.pair_scores(ids, grid.fluxes[case_id : case_id + 1])[0]

    start = perf_counter()
    residual_conditional = templates.conditional(grid, grid.fluxes[case_id])
    proxy_seconds = perf_counter() - start
    arms = {}
    for arm_id, name in enumerate(ARMS):
        start = perf_counter()
        weights = pair_proposal(
            grid, case_id, residual_conditional if name == "residual" else None
        )
        setup_seconds = perf_counter() - start
        if name == "residual":
            setup_seconds += proxy_seconds
        np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-12, rtol=0)
        # The oracle is used exclusively for scoring outside the live estimate.
        peak_inclusion = inclusion_probabilities(weights, BUDGET)[np.argmax(oracle)]
        errors = np.empty(REPEATS)
        hits = np.empty(REPEATS, dtype=bool)
        seconds = np.empty(REPEATS)
        for rep in range(REPEATS):
            seed = [6062, case_id, arm_id, rep]
            start = perf_counter()
            log_z, ids, scores = estimate(weights, seed, evaluate)
            seconds[rep] = perf_counter() - start
            if len(ids) != BUDGET or np.unique(ids).size != BUDGET:
                raise AssertionError("each live run must evaluate 1,024 distinct pairs")
            np.testing.assert_allclose(scores, oracle[ids], atol=1e-9, rtol=0)
            errors[rep] = log_z - exact_log_z2
            hits[rep] = dominant[ids].any()
        flips = (errors + exact_log_odds > 0) != (exact_log_odds > 0)
        arms[name] = ArmResults(
            errors, hits, flips, peak_inclusion, setup_seconds, seconds
        )
    # Retrospective inspection of both orientations of the highest-evidence pair.
    peak_id = np.argmax(oracle)
    left, right = grid.left[peak_id], grid.right[peak_id]
    endpoints = [
        EndpointColumns(
            grid.z[i],
            GRID_LOG_NHI[i % GRID_LOG_NHI.size],
            grid.z[j],
            GRID_LOG_NHI[j % GRID_LOG_NHI.size],
            residual_conditional[i, grid.z == grid.z[j]],
        )
        for i, j in ((left, right), (right, left))
    ]
    return SpectrumResults(
        arms, exact_log_odds, exact_log_z2, int(dominant.sum()), peak, endpoints
    )


def main():
    """Run all 128 estimates with on-demand likelihoods; return per-spectrum results."""
    start = perf_counter()
    grid = PilotGrid()
    common_seconds = perf_counter() - start
    start = perf_counter()
    templates = ResidualTemplates(grid)
    template_seconds = perf_counter() - start
    start = perf_counter()
    oracle = grid.enumerate_pairs()
    oracle_seconds = perf_counter() - start
    results = {}
    print(f"Shared two-spectrum setup (M0/M1 and templates): {common_seconds:.6f} s")
    print(
        f"Offline scoring oracle ({oracle.size:,} likelihoods): {oracle_seconds:.6f} s"
    )
    print(
        f"Residual grid setup ({grid.z.size} by {grid.z.size} Gram matrix): "
        f"{template_seconds:.6f} s"
    )
    print(f"Residual proxy: {2 * grid.left.size:,} directional scores per spectrum")
    print(
        f"Live M2 evaluations: {len(SPECTRA) * len(ARMS) * REPEATS * BUDGET:,}"
        f" ({BUDGET} distinct per run)"
    )
    print("Timing columns omit shared input setup, residual grid setup and oracle")
    passed = True
    for case_id, case in enumerate(SPECTRA):
        result = run_spectrum(grid, templates, case_id, oracle[case_id])
        results[case] = result
        print(
            f"\n{case}: exact logZ2={result.exact_log_z2:.6f}, "
            f"M2/M1 log odds={result.exact_log_odds:+.6f}, "
            f"D90 size={result.dominant_size}, top share={result.peak_share:.6f}"
        )
        print(
            "arm      mean-err median-|err| p90-|err| flips misses rho(top) "
            "setup-ms median-live-ms"
        )
        for name, arm in result.arms.items():
            print(
                f"{name:8} {arm.errors.mean():+8.4f} "
                f"{np.median(abs(arm.errors)):12.5f} "
                f"{arm.p90:10.5f} {arm.flips.sum():5} {(~arm.hits).sum():6} "
                f"{arm.peak_inclusion:8.5f} {1e3 * arm.setup_seconds:8.3f} "
                f"{1e3 * np.median(arm.live_seconds):14.3f}"
            )
        control, residual = result.arms["control"], result.arms["residual"]
        gain = 1 - residual.p90 / control.p90
        passed &= residual.p90 <= 0.25 and gain >= 0.25
        print(f"p90 reduction versus matched control: {gain:.1%}")
        for row in result.endpoint_columns:
            probs = row.column_probabilities
            best = np.argmax(probs)
            exact = np.flatnonzero(GRID_LOG_NHI == row.partner_log_nhi)[0]
            print(
                f"peak anchor ({row.anchor_redshift:.5f}, {row.anchor_log_nhi:.1f}): "
                f"P(partner z={row.partner_redshift:.5f})={100 * probs.sum():.6g}%, "
                f"P(z, logN={GRID_LOG_NHI[best]:.1f})={100 * probs[best]:.6g}%, "
                f"P(exact atom, logN={row.partner_log_nhi:.1f})="
                f"{100 * probs[exact]:.6g}%"
            )
    passed &= (~results["separated"].arms["residual"].hits).sum() <= 3
    for name in ARMS:
        elapsed = common_seconds + (template_seconds if name == "residual" else 0)
        for result in results.values():
            arm = result.arms[name]
            elapsed += arm.setup_seconds + arm.live_seconds.sum()
        print(f"{name} summed setup and 64 live runs on both spectra: {elapsed:.6f} s")
    print(f"Advance under all three approved criteria: {'yes' if passed else 'no'}")
    return results


if __name__ == "__main__":
    main()
