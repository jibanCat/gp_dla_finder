"""Replay block rankings and cutoffs at fixed flux using a saved fresh_pilot NPZ."""

import argparse
import csv
from pathlib import Path

import numpy as np
from block_pilot import allocate
from column_spread_pilot import TOLERANCE
from fresh_pilot import ARM_ID, log_estimate
from multiplicity import COUNT_PRIOR
from proposal_pilot import BUDGET, REPEATS, SPECTRA, PilotGrid
from ranking_pilot import freeze
from scipy.special import logsumexp

ARMS = ("H3-B", "H3-B8", "H4", "H4-B8")
STREAMS = {**ARM_ID, "H4-B8": 9}
GEOMETRIES = ("close", "separated")
SEEDS = 256
LARGE = 1.0


def factorial_designs(grid):
    """Use the same H1 weights and the same two rankings at both cutoffs."""
    designs = freeze(grid, include_blend=False, verbose=False)
    for arms in designs.values():
        gp = arms["H4"]
        arms["H4-B8"] = allocate(gp.weights, gp.rank, n_blocks=8)
    return designs


def select(cache):
    """Freeze every ID before reading log2. Validate the original flux order and M1."""
    fluxes, log1 = cache["fluxes"], cache["log1"]
    grid = PilotGrid()
    for field in ("left", "right"):
        np.testing.assert_array_equal(cache[field], getattr(grid, field))
    n = grid.left.size
    shape = (len(SPECTRA), len(ARMS), REPEATS)
    if fluxes.shape != (len(SPECTRA), REPEATS, grid.mean.size):
        raise ValueError("expected the 64 fresh spectra in geometry, replicate order")
    if log1.shape != (*fluxes.shape[:2], grid.z.size):
        raise ValueError("unexpected M1 table")
    ids = np.empty((*shape, SEEDS, BUDGET), dtype=np.int32)
    rho = np.empty((*shape, n))
    ranks = np.empty((*shape, n), dtype=np.int32)
    for r in range(REPEATS):
        grid = PilotGrid(flux_seeds=[[6063, g, r] for g in range(len(SPECTRA))])
        np.testing.assert_allclose(fluxes[:, r], grid.fluxes, rtol=0, atol=1e-12)
        np.testing.assert_allclose(log1[:, r], grid.log_one, rtol=0, atol=1e-9)
        # Use the saved values even when recomputation differs by roundoff.
        grid.fluxes, grid.log_one = fluxes[:, r], log1[:, r]
        designs = factorial_designs(grid)
        for g, case in enumerate(SPECTRA):
            for m, name in enumerate(ARMS):
                design = designs[case][name]
                rho[g, m, r] = design.rho
                ranks[g, m, r] = design.rank
                for s in range(SEEDS):
                    ids[g, m, r, s] = design.draw([6065, g, STREAMS[name], r, s])
    return ids, rho, ranks


def evaluate(log1, log2, ids, rho, ranks):
    """Score frozen draws. Oracle diagnostics are never inputs to the rankings."""
    if log2.shape != rho[:, 0].shape or not np.isfinite(log2).all():
        raise ValueError("expected one complete finite M2 table per flux")
    log_z2 = logsumexp(log2, axis=-1) - np.log(log2.shape[-1])
    log_z1 = logsumexp(log1, axis=-1) - np.log(log1.shape[-1])
    odds = log_z2 - log_z1 + np.log(COUNT_PRIOR[2] / COUNT_PRIOR[1])
    errors = np.empty(ids.shape[:-1])
    # Track the largest inverse-inclusion contribution in the entire grid,
    # including pairs that never appeared in the 256 draws.
    shape = ids.shape[:3]
    peak_id = np.empty(shape, dtype=int)
    peak_share = np.empty(shape)
    peak_hits = np.empty_like(errors, dtype=bool)
    drawn_peak = np.empty_like(errors, dtype=int)
    for g, m, r in np.ndindex(shape):
        row, inclusion = log2[g, r], rho[g, m, r]
        batch = ids[g, m, r]
        h = np.argmax(row - np.log(inclusion))
        peak_id[g, m, r] = h
        peak_share[g, m, r] = np.exp(row[h] - logsumexp(row))
        peak_hits[g, m, r] = (batch == h).any(axis=1)
        values, probs = row[batch], inclusion[batch]
        errors[g, m, r] = log_estimate(values, probs, row.size, axis=1) - log_z2[g, r]
        maxima = np.argmax(values - np.log(probs), axis=1)
        drawn_peak[g, m, r] = batch[np.arange(len(batch)), maxima]
    flips = (odds[:, None, :, None] > 0) != (odds[:, None, :, None] + errors > 0)
    return dict(
        errors=errors,
        flips=flips,
        log_odds=odds,
        peak_id=peak_id,
        peak_share=peak_share,
        peak_hits=peak_hits,
        drawn_peak=drawn_peak,
        peak_rho=np.take_along_axis(rho, peak_id[..., None], axis=-1)[..., 0],
        peak_rank=np.take_along_axis(ranks, peak_id[..., None], axis=-1)[..., 0],
    )


def metrics(errors, flips, odds):
    """Summarize signed log errors and absolute tails over the given draws."""
    p90, p99 = np.percentile(abs(errors), [90, 99], method="linear")
    return {
        "draws": errors.size,
        "mean_signed": errors.mean(),
        "p90_abs": p90,
        "p99_abs": p99,
        "minimum": errors.min(),
        "maximum": errors.max(),
        "over_025": np.count_nonzero(abs(errors) > TOLERANCE),
        "below_minus_1": np.count_nonzero(errors < -LARGE),
        "above_plus_1": np.count_nonzero(errors > LARGE),
        "m1_to_m2": np.count_nonzero(flips & (odds <= 0)),
        "m2_to_m1": np.count_nonzero(flips & (odds > 0)),
    }


def report(results, csv_path=None, *, geometries=GEOMETRIES, arms=ARMS):
    """Pool equally many draws per sightline and retain conditional counts."""
    rows = []
    for g, geometry in enumerate(geometries):
        odds = results["log_odds"][g]
        for m, arm in enumerate(arms):
            errors, flips = results["errors"][g, m], results["flips"][g, m]
            pooled = metrics(errors, flips, odds[:, None])
            print(geometry, arm, *(f"{k}={v:.8g}" for k, v in pooled.items()))
            for r, (e, f) in enumerate(zip(errors, flips, strict=True)):
                rows.append(
                    dict(
                        geometry=geometry,
                        arm=arm,
                        sightline=r,
                        exact_log_odds=odds[r],
                        **metrics(e, f, odds[r]),
                        peak_id=results["peak_id"][g, m, r],
                        peak_rank=results["peak_rank"][g, m, r],
                        peak_share=results["peak_share"][g, m, r],
                        peak_rho=results["peak_rho"][g, m, r],
                        peak_hits=results["peak_hits"][g, m, r].sum(),
                    )
                )
    if csv_path:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


def trace_extremes(results, ranks, rho):
    """Inspect the largest selected term in each large positive error.

    Group by sightline and pair, then locate the same pair in every design.
    These are retrospective associations. Several terms can contribute.
    """
    for g, geometry in enumerate(GEOMETRIES):
        for m, name in enumerate(ARMS):
            r, s = np.where(results["errors"][g, m] > LARGE)
            if not r.size:
                continue
            peak = results["drawn_peak"][g, m, r, s]
            keys, counts = np.unique(
                np.column_stack((r, peak)), axis=0, return_counts=True
            )
            print(f"{geometry} {name} above +1 nat, ranks and inclusions in {ARMS}")
            for (i, h), count in zip(keys, counts, strict=True):
                print(
                    f"  r={i} pair={h} runs={count}", ranks[g, :, i, h], rho[g, :, i, h]
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="fresh_pilot.py --save-fresh NPZ")
    parser.add_argument("output", type=Path, help="per-draw diagnostics NPZ")
    parser.add_argument("--csv", type=Path, help="conditional counts by sightline")
    args = parser.parse_args(argv)
    with np.load(args.cache, allow_pickle=False) as cache:
        ids, rho, ranks = select(cache)
        print(f"{ids.size // BUDGET:,} draws frozen, {ids.size:,} pair lookups")
        results = evaluate(cache["log1"], cache["log2"], ids, rho, ranks)
    np.savez(args.output, arms=ARMS, **results)
    report(results, args.csv)
    trace_extremes(results, ranks, rho)


if __name__ == "__main__":
    main()
