"""Replay eight product blocks, a continuum GP score and an M1 blend score."""

from time import perf_counter

import numpy as np
from block_pilot import N_BLOCKS, RedshiftBlocks, allocate, run_pilot
from block_pilot import freeze as freeze_baseline
from multiplicity import GRID_LOG_NHI, GRID_Z, score_profiles
from proposal_pilot import SPECTRA
from scipy.special import softmax

STREAMS = {"H3-B": 5, "H3-B8": 6, "H4": 7, "H2": 8}
BATCH = 512


def gp_scores(grid, *, fluxes=None):
    """H4 ranks the broadened-template product with the toy GP covariance."""
    if fluxes is None:
        fluxes = grid.fluxes
    scores = np.empty((len(fluxes), grid.left.size))
    for start in range(0, grid.left.size, BATCH):
        batch = slice(start, start + BATCH)
        # Only the proxy multiplies after broadening. This never calls pair_scores.
        profiles = grid.singles[grid.left[batch]] * grid.singles[grid.right[batch]]
        scores[:, batch] = score_profiles(fluxes, grid.mean, grid.factor, profiles)
    return scores


def blend_scores(grid):
    """H2 compares the pair centroid and log total column to every M1 atom."""
    z = grid.z
    np.testing.assert_array_equal(z, np.repeat(GRID_Z, GRID_LOG_NHI.size))
    n = np.tile(GRID_LOG_NHI, GRID_Z.size)
    column = 10.0**n
    i, j = grid.left, grid.right
    total = column[i] + column[j]
    center = (column[i] * z[i] + column[j] * z[j]) / total
    log_total = np.log10(total)  # Keep totals above the M1 grid.
    dz = np.ptp(GRID_Z) / (GRID_Z.size - 1)
    dn = np.ptp(GRID_LOG_NHI) / (GRID_LOG_NHI.size - 1)
    weights = softmax(grid.log_one, axis=1)
    scores = np.empty((len(SPECTRA), i.size))
    for start in range(0, i.size, BATCH):
        batch = slice(start, start + BATCH)
        distance = ((center[batch, None] - z) / dz) ** 2
        distance += ((log_total[batch, None] - n) / dn) ** 2
        # The two spectra share the geometry but have different M1 posteriors.
        scores[:, batch] = weights @ np.exp(-0.5 * distance).T
    return scores


def freeze(grid, *, include_blend=True, verbose=True):
    """Hold H1 remainder weights fixed and change one choice per comparison."""
    blocks = RedshiftBlocks(grid)
    baseline = freeze_baseline(grid, blocks, product_only=True)
    designs = {}
    start = perf_counter()
    for case, arms in baseline.items():
        product = arms["H3-B"]
        designs[case] = {
            "control": arms["control"],
            "H3-B": product,
            "H3-B8": allocate(product.weights, product.rank, n_blocks=8),
        }
    if verbose:
        elapsed = (perf_counter() - start) * 1e3
        print(f"H3-B8 allocation from existing ranks: {elapsed:.2f} ms")
    methods = [("H4", gp_scores)]
    if include_blend:
        methods.append(("H2", blend_scores))
    for name, score in methods:
        start = perf_counter()
        values = score(grid)
        for case, row in zip(SPECTRA, values, strict=True):
            if name == "H4":
                ranks = blocks.rank_log_scores(row)
            else:
                ranks = blocks.ranks(np.bincount(blocks.block, weights=row))
            q = designs[case]["H3-B"].weights
            designs[case][name] = allocate(q, ranks, n_blocks=N_BLOCKS)
        elapsed = (perf_counter() - start) * 1e3
        if verbose:
            print(f"{name} scores and allocation, both spectra: {elapsed:.2f} ms")
    return designs


def main(argv=None):
    return run_pilot(argv, __doc__, freeze, STREAMS)


if __name__ == "__main__":
    main()
