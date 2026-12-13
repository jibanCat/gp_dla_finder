"""Compare additive and multiplicative partner scores at fixed M2 likelihood cost."""

import argparse
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from column_spread_pilot import (
    TOLERANCE,
    measure_trials,
    report_trials,
    score_proposals,
    spread_columns,
)
from multiplicity import NOISE_SIGMA
from proposal_pilot import BUDGET, SPECTRA, PilotGrid
from residual_partner_pilot import ResidualTemplates, pair_proposal
from scipy.special import softmax
from scipy.stats import rankdata

DESIGNS = ("spread", "product")
RELIABILITY = 0.90


class ProductTemplates:
    """Shared quadratic term for the product of two broadened transmissions."""

    def __init__(self, grid):
        squared = grid.singles**2
        self.penalty = (squared * (grid.mean / NOISE_SIGMA) ** 2) @ squared.T / 2

    def logits(self, grid, flux):
        """Unconditioned symmetric product scores, masked to admissible pairs."""
        # Expand the squared residual, dropping the common flux-only constant.
        weighted = grid.singles * (flux * grid.mean / NOISE_SIGMA**2)
        scores = weighted @ grid.singles.T - self.penalty
        logits = np.full_like(scores, -np.inf)
        left, right = grid.left, grid.right
        logits[left, right] = logits[right, left] = scores[left, right]
        return logits

    def conditional(self, grid, flux):
        return softmax(self.logits(grid, flux), axis=1)


def success_bound(share, rho):
    """Upper bound for one draw of the entire fixed-size design, or inconclusive."""
    lower, upper = np.exp([-TOLERANCE, TOLERANCE])
    terms = share / rho
    # Any individually excessive term must be absent on a successful run.
    allowed = terms[terms <= upper].sum()
    if allowed >= lower:
        return None
    tail = max(0.0, 1.0 - share.sum())
    return min(1.0, tail / (lower - allowed))


@dataclass
class Diagnostics:
    share: np.ndarray
    redshifts: np.ndarray
    block_rank: dict[str, np.ndarray]
    rho: dict[str, np.ndarray]
    bound: dict[str, float | None]


def diagnose(grid, weights, results):
    """Rank redshift blocks by total proposal mass, then inspect the oracle's D90."""
    pairs = np.column_stack((grid.z[grid.left], grid.z[grid.right]))
    _, blocks = np.unique(pairs, axis=0, return_inverse=True)
    blocks = blocks.ravel()
    diagnostics = {}
    for case, result in results.items():
        top = np.flatnonzero(result.dominant)
        top = top[np.argsort(-result.oracle[top], kind="stable")]
        ranks, rho, bounds = {}, {}, {}
        for name in DESIGNS:
            mass = np.bincount(blocks, weights=weights[case][name])
            ranks[name] = rankdata(-mass, method="min")[blocks[top]].astype(int)
            rho[name] = result.rank_rho[name]
            bounds[name] = success_bound(result.rank_share, rho[name])
        diagnostics[case] = Diagnostics(
            result.rank_share, pairs[top], ranks, rho, bounds
        )
    return diagnostics


def preflight(cache=None):
    """Build both designs without the oracle, then score against the reference."""
    grid = PilotGrid()
    weights = {
        case: {"control": pair_proposal(grid, i)} for i, case in enumerate(SPECTRA)
    }
    print(
        f"{grid.left.size:,} admissible unordered pairs per spectrum, "
        f"{grid.z.size**2:,} entries per dense score matrix"
    )
    for name, factory in (("spread", ResidualTemplates), ("product", ProductTemplates)):
        tracemalloc.start()
        try:
            start = perf_counter()
            templates = factory(grid)
            setup = perf_counter() - start
            elapsed = []
            for i, case in enumerate(SPECTRA):
                start = perf_counter()
                conditional = templates.conditional(grid, grid.fluxes[i])
                weights[case][name] = pair_proposal(
                    grid, i, spread_columns(grid, conditional)
                )
                elapsed.append(perf_counter() - start)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        print(
            f"{name}: shared setup {1000 * setup:.3f} ms, "
            f"near/separated {1000 * elapsed[0]:.3f}/{1000 * elapsed[1]:.3f} ms, "
            f"peak traced allocations {peak / 2**20:.2f} MiB"
        )
    results = score_proposals(grid, weights, cache)
    return grid, weights, results, diagnose(grid, weights, results)


def rules_out_trials(diagnostics):
    return any(
        d.bound["product"] is not None and d.bound["product"] < RELIABILITY
        for d in diagnostics.values()
    )


def run_trials(grid, weights, results, diagnostics):
    """The bound is a veto only. An inconclusive screen proceeds to live sampling."""
    if rules_out_trials(diagnostics):
        raise ValueError("the product proposal failed the analytical screen")
    return measure_trials(grid, weights, results, arm="product", arm_id=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oracle-cache", type=Path, help="matching two-spectrum oracle NPZ"
    )
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    grid, weights, results, diagnostics = preflight(args.oracle_cache)
    source = "cached" if args.oracle_cache else "enumerated offline"
    print(f"Scoring oracle: {len(SPECTRA) * grid.left.size:,} values, {source}")
    for case, d in diagnostics.items():
        print(f"\n{case}: D90 in exact evidence order, {BUDGET:,} distinct draws")
        print(
            "rank       z1       z2    share    spread/product block rank and inclusion"
        )
        for r, (share, (z1, z2)) in enumerate(zip(d.share, d.redshifts, strict=True)):
            print(
                f"{r + 1:4d} {z1:8.5f} {z2:8.5f} {share:8.4%}   "
                + "   ".join(
                    f"{d.block_rank[name][r]:3d} {d.rho[name][r]:9.4%}"
                    for name in DESIGNS
                )
            )
        for name, bound in d.bound.items():
            label = "inconclusive" if bound is None else f"at most {bound:.4%}"
            print(f"{name}: single-run success {label}")
    if rules_out_trials(diagnostics):
        print("Screen rules out 90% reliability. Skipping both live trials.")
        return
    if args.preflight_only:
        print("Screen permits live testing. Preflight only.")
        return
    trials = run_trials(grid, weights, results, diagnostics)
    report_trials(trials)
    return diagnostics, trials


if __name__ == "__main__":
    main()
