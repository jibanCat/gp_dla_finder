"""Predeclared holdout. Freeze the sample before a separate oracle and replay."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from block_pilot import RedshiftBlocks, allocate
from column_spread_pilot import TOLERANCE, spread_columns
from factorial_pilot import LARGE, SEEDS, STREAMS, evaluate, report
from fresh_pilot import fresh_oracle
from product_partner_pilot import ProductTemplates
from proposal_pilot import BUDGET, REPEATS, PilotGrid
from ranking_pilot import gp_scores
from residual_partner_pilot import pair_proposal
from scipy.special import logsumexp, softmax

ARMS = ("H3-B8", "H4-B8")
CELLS = (
    "Close comparable",
    "Close unequal",
    "Separated comparable",
    "Separated unequal",
)
GAPS = ((0.013, 0.023), (0.045, 0.080))
WEAK = (20.55, 20.15)
BLOCKS = 8


def injection(g, r):
    """Return two ordered (redshift, log column) pairs at a fixed cell and seed."""
    rng = np.random.default_rng([6066, g, r])
    d = rng.uniform(*GAPS[g // 2])
    z = rng.uniform(3.0, 3.125 - d)
    columns = [WEAK[g % 2]] * 2
    columns[rng.integers(2)] = 20.65
    return [(z, columns[0]), (z + d, columns[1])]


def build_designs(grid, blocks, templates, i):
    """Time common H1 construction and standalone ranking + allocation per flux."""
    start = perf_counter()
    logits = templates.logits(grid, grid.fluxes[i])
    q = pair_proposal(grid, i, spread_columns(grid, softmax(logits, axis=1)))
    common = perf_counter() - start

    def rank(values):
        return allocate(q, blocks.rank_log_scores(values), n_blocks=BLOCKS)

    start = perf_counter()
    product = rank(logits[grid.left, grid.right])
    product_seconds = perf_counter() - start
    start = perf_counter()
    gp = rank(gp_scores(grid, fluxes=grid.fluxes[i : i + 1])[0])
    gp_seconds = perf_counter() - start
    return (product, gp), (common, product_seconds, gp_seconds)


def select():
    """Build all 128 fluxes and draw all pairs without accessing the M2 oracle."""
    shape = (len(CELLS), REPEATS)
    injections = np.array([injection(g, r) for g, r in np.ndindex(shape)])
    start = perf_counter()
    grid = PilotGrid(
        absorber_sets=injections,
        flux_seeds=[[6067, g, r] for g, r in np.ndindex(shape)],
    )
    print(f"Simulation, templates and M0/M1: {perf_counter() - start:.4f} s")
    start = perf_counter()
    blocks, templates = RedshiftBlocks(grid), ProductTemplates(grid)
    print(f"Shared block map and product penalty: {perf_counter() - start:.4f} s")
    count = grid.left.size
    sizes = (len(CELLS), len(ARMS), REPEATS)
    ids = np.empty((*sizes, SEEDS, BUDGET), dtype=np.int32)
    rho = np.empty((*sizes, count))
    ranks = np.empty((*sizes, count), dtype=np.int32)
    setup = np.empty((*shape, 3))
    sampling = np.empty(sizes)
    for i, (g, r) in enumerate(np.ndindex(shape)):
        designs, setup[g, r] = build_designs(grid, blocks, templates, i)
        for m, (name, design) in enumerate(zip(ARMS, designs, strict=True)):
            rho[g, m, r], ranks[g, m, r] = design.rho, design.rank
            start = perf_counter()
            for s in range(SEEDS):
                ids[g, m, r, s] = design.draw([6068, g, STREAMS[name], r, s])
            sampling[g, m, r] = perf_counter() - start
    print(f"Frozen {ids.size // BUDGET:,} draws, {ids.size:,} selected pairs")
    print(
        "Median ms per flux, H1 common / product only / GP only:",
        1000 * np.median(setup, axis=(0, 1)),
    )
    print(
        "Median per-flux ms/draw by arm:",
        1000 * np.median(sampling, axis=(0, 2)) / SEEDS,
    )
    return dict(
        injections=injections.reshape(*shape, 2, 2),
        fluxes=grid.fluxes.reshape(*shape, -1),
        log1=grid.log_one.reshape(*shape, -1),
        left=grid.left,
        right=grid.right,
        ids=ids,
        rho=rho,
        ranks=ranks,
        setup_seconds=setup,
        sampling_seconds=sampling,
    )


def reference(selected):
    """Enumerate once after the draw archive is closed, batched over spectra."""
    grid = PilotGrid()
    np.testing.assert_array_equal(selected["left"], grid.left)
    np.testing.assert_array_equal(selected["right"], grid.right)
    start = perf_counter()
    log2 = fresh_oracle(grid, selected["fluxes"])
    print(
        f"Shared oracle: {log2.size:,} exact scores in {perf_counter() - start:.4f} s"
    )
    return log2


def event_rows(results, log2, ids, rho, ranks):
    """Trace each reversal or large error, with both designs' inclusion and rank."""
    e = results["errors"]
    for g, m, r, s in np.argwhere((abs(e) > LARGE) | results["flips"]):
        row = log2[g, r]
        peak = results["drawn_peak"][g, m, r, s]
        # The largest exact contributor missing from an underestimate can
        # explain it better than the largest term that happened to be drawn.
        absent = row.copy()
        absent[ids[g, m, r, s]] = -np.inf
        missed = absent.argmax()
        total = logsumexp(row)
        event = dict(
            cell=CELLS[g],
            arm=ARMS[m],
            sightline=r,
            seed=s,
            error=e[g, m, r, s],
            log_odds=results["log_odds"][g, r],
            reversal=int(results["flips"][g, m, r, s]),
        )
        for prefix, h in (("drawn", peak), ("missed", missed)):
            event[prefix + "_id"] = h
            event[prefix + "_share"] = np.exp(row[h] - total)
            for j, label in enumerate(("product", "gp")):
                event[f"{prefix}_{label}_rank"] = ranks[g, j, r, h]
                event[f"{prefix}_{label}_rho"] = rho[g, j, r, h]
        yield event


def score(selected, log2, directory):
    """Report the locked gate, all flux summaries and every event for review."""
    ids, rho, ranks = selected["ids"], selected["rho"], selected["ranks"]
    results = evaluate(selected["log1"], log2, ids, rho, ranks)
    np.savez(
        directory / "summary.npz",
        arms=ARMS,
        cells=CELLS,
        injections=selected["injections"],
        **results,
    )
    report(results, directory / "sightlines.csv", geometries=CELLS, arms=ARMS)
    passed = np.percentile(abs(results["errors"]), 90, axis=(2, 3)) <= TOLERANCE
    print(f"Pass by cell for {ARMS}:\n{passed}")
    with (directory / "events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = None
        for event in event_rows(results, log2, ids, rho, ranks):
            if writer is None:
                writer = csv.DictWriter(
                    handle, fieldnames=list(event), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="rescore an existing selection and oracle without new likelihoods",
    )
    args = parser.parse_args()
    directory = args.directory
    sample = directory / "selected.npz"
    oracle = directory / "oracle.npy"
    if not args.replay:
        directory.mkdir(parents=True, exist_ok=True)
        if sample.exists() or oracle.exists():
            parser.error("use --replay for existing archives or choose a new directory")
        np.savez(sample, **select())
        with np.load(sample, allow_pickle=False) as selected:
            np.save(oracle, reference(selected))
    with np.load(sample, allow_pickle=False) as selected:
        score(selected, np.load(oracle, allow_pickle=False), directory)


if __name__ == "__main__":
    main()
