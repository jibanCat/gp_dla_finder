"""Replay two fixed M2 block allocations using a separate finite-grid oracle."""

import argparse
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from column_spread_pilot import (
    TOLERANCE,
    TrialResults,
    report_trials,
    scoring_oracle,
    spread_columns,
)
from multiplicity import COUNT_PRIOR, GRID_LOG_NHI
from product_partner_pilot import ProductTemplates, success_bound
from proposal_design import inclusion_probabilities, sample_distinct
from proposal_pilot import BUDGET, REPEATS, SPECTRA, PilotGrid, dominant_pairs
from residual_partner_pilot import pair_proposal
from scipy.special import logsumexp, softmax

STREAMS = {"H1": 3, "H3-A": 4, "H3-B": 5}
N_BLOCKS = 4


@dataclass
class Allocation:
    """Frozen proposal, first-order probabilities and forced set before scoring."""

    weights: np.ndarray
    rank: np.ndarray
    fixed: np.ndarray
    remaining: np.ndarray
    rho: np.ndarray

    def draw(self, seed):
        local, inclusion = sample_distinct(
            self.weights[self.remaining],
            BUDGET - len(self.fixed),
            np.random.default_rng(seed),
        )
        ids = np.concatenate((self.fixed, self.remaining[local]))
        if len(ids) != BUDGET or np.unique(ids).size != BUDGET:
            raise AssertionError("each replay must select 1,024 distinct pairs")
        np.testing.assert_array_equal(self.rho[ids[len(self.fixed) :]], inclusion)
        return ids


def allocate(q, ranks, *, n_blocks):
    """Reserve complete blocks, then cap and rescale H1 on the complement."""
    mask = ranks <= n_blocks
    fixed = np.flatnonzero(mask)
    remaining = np.flatnonzero(~mask)
    if fixed.size != n_blocks * len(GRID_LOG_NHI) ** 2:
        raise ValueError("incomplete redshift blocks")
    rho = np.ones_like(q)
    rho[remaining] = inclusion_probabilities(q[remaining], BUDGET - fixed.size)
    np.testing.assert_allclose(rho.sum(), BUDGET, rtol=0, atol=1e-9)
    return Allocation(q, ranks, fixed, remaining, rho)


class RedshiftBlocks:
    """Group the unordered pair IDs once, in increasing redshift tuple order."""

    def __init__(self, grid):
        pairs = np.column_stack((grid.z[grid.left], grid.z[grid.right]))
        nodes, block, counts = np.unique(
            pairs, axis=0, return_inverse=True, return_counts=True
        )
        if not np.all(counts == len(GRID_LOG_NHI) ** 2):
            raise ValueError("expected a full column grid at each redshift pair")
        self.block = block.ravel()
        self.grouped = np.argsort(self.block, kind="stable").reshape(len(nodes), -1)

    def ranks(self, scores):
        # np.unique sorted the block labels lexicographically. Keep that tie break.
        order = np.argsort(-scores, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(1, len(order) + 1)
        return rank[self.block]

    def rank_log_scores(self, scores):
        """Rank sums of exponentiated pair scores without underflow in the tail."""
        return self.ranks(logsumexp(scores[self.grouped], axis=1))


def freeze(grid, blocks=None, *, product_only=False):
    """Build all rankings using the fluxes and M1, before reading any M2 values."""
    if blocks is None:
        blocks = RedshiftBlocks(grid)

    templates = ProductTemplates(grid)
    designs = {}
    for i, case in enumerate(SPECTRA):
        logits = templates.logits(grid, grid.fluxes[i])
        q = pair_proposal(grid, i, spread_columns(grid, softmax(logits, axis=1)))
        np.testing.assert_allclose(q.sum(), 1, rtol=0, atol=1e-12)
        rank_a = blocks.ranks(np.bincount(blocks.block, weights=q))
        rank_b = blocks.rank_log_scores(logits[grid.left, grid.right])
        designs[case] = {
            "control": allocate(pair_proposal(grid, i), rank_a, n_blocks=0),
            "H3-B": allocate(q, rank_b, n_blocks=N_BLOCKS),
        }
        if not product_only:
            designs[case]["H1"] = allocate(q, rank_a, n_blocks=0)
            designs[case]["H3-A"] = allocate(q, rank_a, n_blocks=N_BLOCKS)
    return designs


def screen(arms, oracle, streams=STREAMS):
    """Score the frozen sets and inspect individual contributions on a hit."""
    dominant, _ = dominant_pairs(oracle)
    top = np.flatnonzero(dominant)
    top = top[np.argsort(-oracle[top], kind="stable")]
    share = np.exp(oracle - logsumexp(oracle))
    diagnostics = {}
    for name in streams:
        design = arms[name]
        rho = design.rho[top]
        covered = share[design.fixed].sum()
        bound = success_bound(share[top], rho)
        label = "inconclusive" if bound is None else f"at most {bound:.4%}"
        print(
            f"{name}: {design.fixed.size} reserved pairs, {covered:.12g} exact share, "
            f"D90 tail bound {label}"
        )
        diagnostics[name] = {
            "share": share[top],
            "rho": rho,
            "rank": design.rank[top],
            "covered": covered,
        }
        for index in np.flatnonzero(share[top] / rho > np.exp(TOLERANCE)):
            print(
                f"  Rank {index + 1} individually overshoots on inclusion "
                f"(probability {rho[index]:.6%}, "
                f"term {share[top[index]] / rho[index]:.6f})"
            )
    print(
        "D90 rank + share, then block rank and pair inclusion for "
        + " / ".join(streams)
    )
    for r, value in enumerate(share[top]):
        print(
            f"{r + 1:4} {value:9.5%}   "
            + "   ".join(
                f"{d['rank'][r]:3} {d['rho'][r]:9.5%}" for d in diagnostics.values()
            )
        )
    return diagnostics


def replay(case_id, arms, oracle, log_one, streams=STREAMS, *, selected=None):
    """Replay the exact estimator. No lookup is used to choose a pair."""
    log_z = logsumexp(oracle) - np.log(oracle.size)
    log_z1 = logsumexp(log_one) - np.log(log_one.size)
    log_odds = log_z - log_z1 + np.log(COUNT_PRIOR[2] / COUNT_PRIOR[1])
    dominant, _ = dominant_pairs(oracle)

    def replay_arm(design, stream):
        errors = np.empty(REPEATS)
        hits = np.empty(REPEATS, dtype=bool)
        for rep in range(REPEATS):
            ids = design.draw([6062, case_id, stream, rep])
            if selected is not None:
                selected[stream, rep] = ids
            weighted = oracle[ids] - np.log(design.rho[ids])
            errors[rep] = logsumexp(weighted) - np.log(oracle.size) - log_z
            hits[rep] = dominant[ids].any()
        return errors, hits

    control_errors, _ = replay_arm(arms["control"], 0)
    trials = {}
    for name, stream in streams.items():
        errors, hits = replay_arm(arms[name], stream)
        flips = (log_odds + errors > 0) != (log_odds > 0)
        trials[name] = TrialResults(errors, hits, flips, control_errors)
    return trials


def run_pilot(argv, description, build_designs, streams):
    """Freeze every arm before opening the scoring table, then screen and replay."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--oracle-cache", type=Path, help="matching two-spectrum NPZ")
    parser.add_argument("--preflight-only", action="store_true", help="skip replay")
    args = parser.parse_args(argv)
    grid = PilotGrid()
    width = len(GRID_LOG_NHI) ** 2
    print(
        f"{grid.left.size // width} blocks of {width} pairs, {grid.left.size:,} scores"
    )
    tracemalloc.start()
    try:
        start = perf_counter()
        designs = build_designs(grid)
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(
        f"All allocations: {elapsed * 1000:.2f} ms, peak traced {peak / 2**20:.2f} MiB"
    )
    oracle = scoring_oracle(grid, args.oracle_cache)
    source = "cached" if args.oracle_cache else "enumerated offline"
    print(f"{oracle.size:,} {source} oracle values. Zero live M2 calls.")
    diagnostics = {}
    for i, case in enumerate(SPECTRA):
        print(f"\n{case}")
        diagnostics[case] = screen(designs[case], oracle[i], streams)
    if args.preflight_only:
        return diagnostics, None
    trials = {
        case: replay(i, designs[case], oracle[i], grid.log_one[i], streams)
        for i, case in enumerate(SPECTRA)
    }
    for name in streams:
        print(f"\n{name}, offline replay, {BUDGET:,} distinct pairs per estimate")
        report_trials({case: arms[name] for case, arms in trials.items()})
    return diagnostics, trials


def main(argv=None):
    return run_pilot(argv, __doc__, freeze, STREAMS)


if __name__ == "__main__":
    main()
