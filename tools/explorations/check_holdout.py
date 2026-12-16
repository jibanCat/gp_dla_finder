"""Audit four preselected pair IDs on all holdout fluxes by dense Cholesky.

Share only the atomic profile and instrumental kernel with the scorer.
Reconstruct the toy grid and covariance here to catch normalization, indexing
and convolution errors without invoking the pilot likelihood service.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, convolution_matrix, solve_triangular

from gp_dla_finder.voigt import lsf_kernel, voigt_absorption

PAIR_IDS = (0, 9280, 18560, 27839)


def dense_scores(fluxes, transmission):
    """Return normalized Gaussian log densities, one per saved flux vector."""
    n = transmission.size
    x = np.linspace(-1, 1, n)
    location = transmission * (0.93 + 0.04 * np.cos(3 * x))
    mode = 0.10 * (1 + 0.5 * x)
    covariance = np.outer(mode, mode) * np.outer(transmission, transmission)
    covariance += 0.19**2 * np.eye(n)
    chol = cholesky(covariance, lower=True)
    whitened = solve_triangular(chol, (fluxes - location).T, lower=True)
    normalization = n * np.log(2 * np.pi) + 2 * np.log(chol.diagonal()).sum()
    return -0.5 * (normalization + np.sum(whitened**2, axis=0))


def check(selected, oracle):
    """Check saved data for all 128 sightlines, using zero-based pair IDs."""
    wave = 4950.0 * 10 ** (np.arange(-124, 125) * 1e-4)
    lsf = convolution_matrix(lsf_kernel("desi-r3000-7tap"), wave.size, mode="valid")
    zs = np.repeat(np.linspace(3.0, 3.125, 32), 8)
    columns = np.tile(np.linspace(19.8, 21.2, 8), 32)
    left, right = np.triu_indices(zs.size, k=1)
    valid = zs[right] - zs[left] >= 3000.0 / 299792.458
    left, right = left[valid], right[valid]
    np.testing.assert_array_equal(selected["left"], left)
    np.testing.assert_array_equal(selected["right"], right)
    fluxes = selected["fluxes"]
    if fluxes.shape != (4, 32, lsf.shape[0]) or oracle.shape != (4, 32, left.size):
        raise ValueError("expected four cells of 32 fluxes and their full M2 table")

    def intrinsic(i):
        return voigt_absorption(
            wave, 10 ** columns[i], zs[i], num_lines=1, broadening=False
        )

    maximum = 0.0
    for h in PAIR_IDS:
        profile = lsf @ (intrinsic(left[h]) * intrinsic(right[h]))
        scores = dense_scores(fluxes.reshape(-1, profile.size), profile)
        saved = oracle[..., h].ravel()
        if not (np.isfinite(scores).all() and np.isfinite(saved).all()):
            raise ValueError(f"nonfinite score for pair ID {h}")
        np.testing.assert_allclose(saved, scores, rtol=0, atol=1e-9)
        maximum = max(maximum, np.max(abs(scores - saved)))
    print(f"{len(PAIR_IDS) * 128} dense checks, max difference {maximum:.6g} nat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selected", type=Path, help="holdout selected.npz")
    parser.add_argument("oracle", type=Path, help="corresponding oracle.npy")
    args = parser.parse_args()
    with np.load(args.selected, allow_pickle=False) as selected:
        check(selected, np.load(args.oracle, mmap_mode="r", allow_pickle=False))


if __name__ == "__main__":
    main()
