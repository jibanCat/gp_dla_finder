"""Test the approved redshift-only partner proposal on the two M2 toy spectra."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from multiplicity import COUNT_PRIOR
from proposal_design import inclusion_probabilities
from proposal_pilot import BUDGET, REPEATS, SPECTRA, PilotGrid, dominant_pairs
from residual_partner_pilot import ResidualTemplates, estimate, pair_proposal
from scipy.special import logsumexp

TOLERANCE = 0.25


def spread_columns(grid, residual):
    """Keep each admissible redshift's residual mass; share it across its columns."""
    spread = np.zeros_like(residual)
    for z in np.unique(grid.z):
        columns = grid.z == z
        # Admissibility on this grid depends only on the redshift separation.
        spread[:, columns] = (
            residual[:, columns].sum(axis=1, keepdims=True) / columns.sum()
        )
    np.testing.assert_allclose(spread.sum(axis=1), 1, rtol=0, atol=1e-12)
    return spread


def scoring_oracle(grid, cache):
    """Read a previous NPZ by endpoint IDs or enumerate a separate scoring reference."""
    if cache is None:
        return grid.enumerate_pairs()
    with np.load(cache, allow_pickle=False) as exact:
        np.testing.assert_array_equal(exact["z"], grid.z)
        np.testing.assert_allclose(exact["log0"], grid.log_null, rtol=0, atol=1e-9)
        np.testing.assert_allclose(exact["log1"], grid.log_one, rtol=0, atol=1e-9)
        left = np.minimum(exact["i"], exact["j"])
        right = np.maximum(exact["i"], exact["j"])
        order = np.lexsort((right, left))
        np.testing.assert_array_equal(left[order], grid.left)
        np.testing.assert_array_equal(right[order], grid.right)
        scores = exact["log2"][:, order]
        if (
            scores.shape != (len(SPECTRA), grid.left.size)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("expected a complete finite two-spectrum oracle")
        return scores


@dataclass
class Preflight:
    oracle: np.ndarray
    exact_log_z: float
    exact_log_odds: float
    dominant: np.ndarray
    rank_share: np.ndarray
    rank_rho: dict[str, np.ndarray]
    expected_mass: dict[str, float]
    min_inclusion: float


def preflight(cache=None):
    """Freeze proposals before scoring inclusion by exact evidence rank."""
    grid = PilotGrid()
    templates = ResidualTemplates(grid)
    weights = {}
    for case_id, case in enumerate(SPECTRA):
        residual = templates.conditional(grid, grid.fluxes[case_id])
        weights[case] = {
            "control": pair_proposal(grid, case_id),
            "residual": pair_proposal(grid, case_id, residual),
            "spread": pair_proposal(grid, case_id, spread_columns(grid, residual)),
        }
    return grid, weights, score_proposals(grid, weights, cache)


def score_proposals(grid, weights, cache):
    """Compare frozen partner designs against the same scoring oracle."""
    results = {}
    for case_id, (case, oracle) in enumerate(
        zip(SPECTRA, scoring_oracle(grid, cache), strict=True)
    ):
        log_sum = logsumexp(oracle)
        exact_log_z = log_sum - np.log(oracle.size)
        exact_log_z1 = logsumexp(grid.log_one[case_id]) - np.log(grid.z.size)
        exact_log_odds = (
            exact_log_z - exact_log_z1 + np.log(COUNT_PRIOR[2] / COUNT_PRIOR[1])
        )
        dominant, _ = dominant_pairs(oracle)
        top = np.flatnonzero(dominant)
        top = top[np.argsort(-oracle[top], kind="stable")]
        share = np.exp(oracle - log_sum)
        rank_rho, expected_mass = {}, {}
        for name, proposal in weights[case].items():
            np.testing.assert_allclose(proposal.sum(), 1, rtol=0, atol=1e-12)
            inclusion = inclusion_probabilities(proposal, BUDGET)
            rank_rho[name] = inclusion[top]
            expected_mass[name] = share @ inclusion
            if name == "spread":
                minimum = inclusion.min()
        results[case] = Preflight(
            oracle,
            exact_log_z,
            exact_log_odds,
            dominant,
            share[top],
            rank_rho,
            expected_mass,
            minimum,
        )
    return results


def rules_out_trials(separated):
    """Both hit and miss must exclude the accuracy band to skip the live stage."""
    share = separated.rank_share[0]
    rho = separated.rank_rho["spread"][0]
    hit_too_high = share / rho > np.exp(TOLERANCE)
    miss_too_low = (1 - share) / separated.min_inclusion < np.exp(-TOLERANCE)
    return hit_too_high and miss_too_low


def run_trials(grid, weights, results):
    """Measure one new arm live. Replay the published control for the matched gate."""
    if rules_out_trials(results["separated"]):
        raise ValueError("the separated-spectrum bounds exclude the target")
    return measure_trials(grid, weights, results, arm="spread", arm_id=2)


def measure_trials(grid, weights, results, *, arm, arm_id):
    """Evaluate the chosen screened arm and replay the original matched control."""
    trials = {}
    n_live = 0
    for case_id, (case, result) in enumerate(results.items()):
        errors, hits, seconds = [], [], []
        control_errors = []

        def evaluate(ids, flux=grid.fluxes[case_id : case_id + 1]):
            nonlocal n_live
            if ids.size != BUDGET or np.unique(ids).size != BUDGET:
                raise AssertionError("each run must pay for 1,024 distinct pairs")
            n_live += ids.size
            return grid.pair_scores(ids, flux)[0]

        for rep in range(REPEATS):
            start = perf_counter()
            log_z, ids, scores = estimate(
                weights[case][arm], [6062, case_id, arm_id, rep], evaluate
            )
            seconds.append(perf_counter() - start)
            np.testing.assert_allclose(scores, result.oracle[ids], rtol=0, atol=1e-9)
            errors.append(log_z - result.exact_log_z)
            hits.append(result.dominant[ids].any())
            control_z, _, _ = estimate(
                weights[case]["control"],
                [6062, case_id, 0, rep],
                result.oracle.__getitem__,
            )
            control_errors.append(control_z - result.exact_log_z)
        errors = np.asarray(errors)
        flips = (result.exact_log_odds + errors > 0) != (result.exact_log_odds > 0)
        trials[case] = TrialResults(
            errors, np.array(hits), flips, np.array(control_errors)
        )
        print(
            f"{case}: median live sampling time {1000 * np.median(seconds):.3f} ms/run"
        )
    print(f"Live M2 likelihood evaluations: {n_live:,}")
    return trials


@dataclass
class TrialResults:
    errors: np.ndarray
    hits: np.ndarray
    flips: np.ndarray
    control_errors: np.ndarray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oracle-cache",
        type=Path,
        help="optional previous oracle NPZ (z, i, j, log0, log1, log2)",
    )
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    grid, weights, results = preflight(args.oracle_cache)
    print(f"Preflight including oracle access: {perf_counter() - start:.4f} s")
    print(
        f"Offline scoring reference: {len(SPECTRA) * grid.left.size:,} values "
        f"{'read from cache' if args.oracle_cache else 'enumerated separately'}"
    )
    for case, result in results.items():
        print(f"\n{case}: dominant pairs in descending order; probabilities in percent")
        print("rank   share  control residual  spread")
        for rank, row in enumerate(
            zip(result.rank_share, *result.rank_rho.values(), strict=True), 1
        ):
            print(f"{rank:4d} " + " ".join(f"{100 * x:7.3f}" for x in row))
        print(
            "Expected fraction of exact evidence visited: "
            + ", ".join(
                f"{arm} {mass:.4%}" for arm, mass in result.expected_mass.items()
            )
        )
    sep = results["separated"]
    print(
        f"Separated: hit needs {sep.rank_share[0] * np.exp(-TOLERANCE):.4%}; "
        f"actual spread inclusion {sep.rank_rho['spread'][0]:.4%}"
    )
    if rules_out_trials(sep) or args.preflight_only:
        print("Preflight only; 0 live pair evaluations.")
        return
    trials = run_trials(grid, weights, results)
    report_trials(trials)
    return results, trials


def report_trials(trials):
    """Apply the same two-spectrum empirical gates to each new partner arm."""
    passed = True
    for case, trial in trials.items():
        median, p90 = np.percentile(abs(trial.errors), [50, 90])
        gain = 1 - p90 / np.percentile(abs(trial.control_errors), 90)
        within = np.count_nonzero(abs(trial.errors) <= TOLERANCE)
        misses = np.count_nonzero(~trial.hits)
        passed &= p90 <= TOLERANCE and gain >= 0.25
        gain_text = ">99.9999%" if 0.999999 < gain < 1 else f"{gain:.4%}"
        print(
            f"{case}: median {median:.7g}, P90 {p90:.7g} nats, gain {gain_text}, "
            f"misses {misses}/{REPEATS}, flips {trial.flips.sum()}/{REPEATS}, "
            f"within tolerance {within}/{REPEATS}"
        )
    passed &= np.count_nonzero(~trials["separated"].hits) <= 3
    print(f"Advance under all three approved criteria: {'yes' if passed else 'no'}")


if __name__ == "__main__":
    main()
