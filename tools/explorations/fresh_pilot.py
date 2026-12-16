"""Confirm fixed M2 replays live, then test frozen designs on independent sightlines."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from block_pilot import replay
from column_spread_pilot import TOLERANCE, TrialResults, report_trials, scoring_oracle
from multiplicity import COUNT_PRIOR
from proposal_pilot import BUDGET, REPEATS, SPECTRA, PilotGrid, dominant_pairs
from ranking_pilot import STREAMS, freeze
from scipy.special import logsumexp

ELIGIBLE = ("H3-B8", "H4")
ARMS = ("control", "H3-B", *ELIGIBLE)
ARM_ID = {"control": 0, **{name: STREAMS[name] for name in ARMS[1:]}}
SHAPE = (len(SPECTRA), len(ARMS), REPEATS)


def log_estimate(scores, rho, size, *, axis=None):
    """The fixed pairs have inclusion one. Each selected likelihood enters once."""
    return logsumexp(scores - np.log(rho), axis=axis) - np.log(size)


def confirm_fixed(cache):
    """Compare on-demand scores with the original 6062 replay at the same IDs."""
    grid = PilotGrid()
    start = perf_counter()
    designs = freeze(grid, include_blend=False, verbose=False)
    print(f"Fixed proposals, both spectra: {(perf_counter() - start) * 1000:.2f} ms")
    reference = scoring_oracle(grid, cache)
    source = "cached" if cache else "enumerated offline"
    print(f"Fixed reference: {reference.size:,} {source} values")
    fixed_errors = np.empty(SHAPE)
    times = {arm: [] for arm in ELIGIBLE}
    live = 0
    max_score_error = max_replay_error = 0.0
    for g, case in enumerate(SPECTRA):
        oracle = reference[g]
        exact = logsumexp(oracle) - np.log(oracle.size)
        arms = designs[case]
        selected = {}
        trials = replay(
            g,
            arms,
            oracle,
            grid.log_one[g],
            streams={name: ARM_ID[name] for name in ARMS[1:]},
            selected=selected,
        )
        fixed_errors[g, 0] = trials["H3-B"].control_errors
        for m, name in enumerate(ARMS[1:], 1):
            fixed_errors[g, m] = trials[name].errors
            if name not in ELIGIBLE:
                continue
            design = arms[name]
            for r in range(REPEATS):
                seed = [6062, g, ARM_ID[name], r]
                start = perf_counter()
                ids = design.draw(seed)
                scores = grid.pair_scores(ids, grid.fluxes[g : g + 1])[0]
                times[name].append(perf_counter() - start)
                live += ids.size
                np.testing.assert_array_equal(ids, selected[ARM_ID[name], r])
                np.testing.assert_allclose(scores, oracle[ids], rtol=0, atol=1e-9)
                error = log_estimate(scores, design.rho[ids], oracle.size) - exact
                expected = fixed_errors[g, m, r]
                np.testing.assert_allclose(error, expected, rtol=0, atol=1e-9)
                max_score_error = max(max_score_error, abs(scores - oracle[ids]).max())
                max_replay_error = max(max_replay_error, abs(error - expected))
    for arm, values in times.items():
        print(
            f"{arm}: {len(values) * BUDGET:,} live calls, median sampling plus "
            f"likelihood {np.median(values) * 1000:.3f} ms/run"
        )
    print(
        f"Fixed live calls: {live:,}. Maximum differences in nats: "
        f"log likelihood {max_score_error:.3g}, signed error {max_replay_error:.3g}"
    )
    return fixed_errors


@dataclass
class FreshDraws:
    """Store only the selected pair IDs and inclusions alongside the mock inputs."""

    fluxes: np.ndarray
    log1: np.ndarray
    ids: np.ndarray
    rho: np.ndarray


def select_fresh(grid):
    """Freeze and sample all four arms on each flux before any fresh oracle access."""
    fluxes = np.empty((len(SPECTRA), REPEATS, grid.mean.size))
    log1 = np.empty((len(SPECTRA), REPEATS, grid.z.size))
    ids = np.empty((*SHAPE, BUDGET), dtype=int)
    rho = np.empty_like(ids, dtype=float)
    setup = sampling = 0.0
    for r in range(REPEATS):
        batch = PilotGrid(flux_seeds=[[6063, g, r] for g in range(len(SPECTRA))])
        fluxes[:, r] = batch.fluxes
        log1[:, r] = batch.log_one
        start = perf_counter()
        designs = freeze(batch, include_blend=False, verbose=False)
        setup += perf_counter() - start
        start = perf_counter()
        for g, case in enumerate(SPECTRA):
            for m, name in enumerate(ARMS):
                design = designs[case][name]
                chosen = design.draw([6064, g, ARM_ID[name], r])
                ids[g, m, r] = chosen
                rho[g, m, r] = design.rho[chosen]
        sampling += perf_counter() - start
    print(
        f"{len(SPECTRA) * REPEATS} fresh sightlines: {setup:.3f} s proposals, "
        f"{sampling:.3f} s for all {len(ARMS)} arms' draws"
    )
    return FreshDraws(fluxes, log1, ids, rho)


def fresh_oracle(grid, fluxes):
    """Share each jointly convolved profile across the frozen fresh fluxes."""
    flat = fluxes.reshape(-1, grid.mean.size)
    scores = np.empty((len(flat), grid.left.size))
    for first in range(0, grid.left.size, 128):
        ids = np.arange(first, min(first + 128, grid.left.size))
        scores[:, ids] = grid.pair_scores(ids, flat)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite fresh oracle")
    return scores.reshape(*fluxes.shape[:2], grid.left.size)


def evaluate(draws, oracle):
    """Score each method once per fresh spectrum, including every realized margin."""
    errors = np.empty(SHAPE)
    hits = np.empty(SHAPE, dtype=bool)
    log_z = logsumexp(oracle, axis=-1) - np.log(oracle.shape[-1])
    log_z1 = logsumexp(draws.log1, axis=-1) - np.log(draws.log1.shape[-1])
    odds = log_z - log_z1 + np.log(COUNT_PRIOR[2] / COUNT_PRIOR[1])
    for g, r in np.ndindex(log_z.shape):
        row = oracle[g, r]
        dominant, _ = dominant_pairs(row)
        for m in range(len(ARMS)):
            ids = draws.ids[g, m, r]
            estimate = log_estimate(row[ids], draws.rho[g, m, r], row.size)
            errors[g, m, r] = estimate - log_z[g, r]
            hits[g, m, r] = dominant[ids].any()
    flips = (odds[:, None, :] + errors > 0) != (odds[:, None, :] > 0)
    return dict(errors=errors, hits=hits, flips=flips, log_odds=odds)


def trace_failures(draws, oracle, errors):
    """Inspect the existing inverse-inclusion terms after scoring the two finalists."""
    for g, case in enumerate(SPECTRA):
        for name in ELIGIBLE:
            m = ARMS.index(name)
            for r in np.flatnonzero(abs(errors[g, m]) > TOLERANCE):
                row = oracle[g, r]
                ids, rho = draws.ids[g, m, r], draws.rho[g, m, r]
                share = np.exp(row[ids] - logsumexp(row))
                j = np.argmax(share / rho)
                print(
                    f"{case} geometry, {name}, r={r}, error {errors[g, m, r]:+.6f}: "
                    f"largest term at ID {ids[j]}, share {share[j]:.5%}, "
                    f"inclusion {rho[j]:.5%}, term {share[j] / rho[j]:.6g}"
                )


def report(errors, hits, flips, log_odds):
    """Apply the original error and miss thresholds separately by geometry."""
    for g, case in enumerate(SPECTRA):
        print(
            f"{case} geometry: exact log odds range "
            f"{log_odds[g].min():.4f} to {log_odds[g].max():.4f}"
        )
    for m, name in enumerate(ARMS):
        print(f"\n{name}, fresh sightlines, {BUDGET:,} distinct pairs per estimate")
        trials = {
            case: TrialResults(errors[g, m], hits[g, m], flips[g, m], errors[g, 0])
            for g, case in enumerate(SPECTRA)
        }
        report_trials(trials)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oracle-cache", type=Path, help="previous fixed two-spectrum NPZ"
    )
    parser.add_argument("--output", type=Path, help="save numeric results for plotting")
    parser.add_argument(
        "--save-fresh", type=Path, help="save the fresh oracle, fluxes and draws as NPZ"
    )
    args = parser.parse_args(argv)
    fixed_errors = confirm_fixed(args.oracle_cache)
    grid = PilotGrid()
    draws = select_fresh(grid)
    start = perf_counter()
    oracle = fresh_oracle(grid, draws.fluxes)
    print(
        f"Fresh offline oracle: {oracle.size:,} likelihoods in "
        f"{perf_counter() - start:.3f} s, shared by all arms"
    )
    results = evaluate(draws, oracle)
    report(**results)
    trace_failures(draws, oracle, results["errors"])
    if args.output:
        np.savez(args.output, arms=ARMS, fixed_errors=fixed_errors, **results)
    if args.save_fresh:
        np.savez(
            args.save_fresh,
            **vars(draws),
            log2=oracle,
            left=grid.left,
            right=grid.right,
        )


if __name__ == "__main__":
    main()
