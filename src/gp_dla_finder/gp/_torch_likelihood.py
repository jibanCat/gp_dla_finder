"""Batched FP64 evaluation of the scalar Gaussian in gp/likelihood.py."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .likelihood import _LOG_2PI

if TYPE_CHECKING:
    from .evidence import AssembledModel
    from .spectrum import PreparedSpectrum

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("The torch likelihood requires gp_dla_finder[torch]") from exc


def prepare_profile_likelihood(
    prepared: PreparedSpectrum, assembled: AssembledModel, device: str
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a scorer for a batch of absorption profiles on one spectrum.

    Each row corresponds to the scalar call in ``gp.evidence._score_profiles``::

        log_mvnpdf_low_rank(
            flux,
            mean * absorption,
            base_M * absorption[:, None],
            absorption_variance * absorption**2 + noise_variance,
        )

    In the scalar equations below, M is the factor *after* absorption and y is
    the flux after subtracting the absorbed mean. D = diag(d) is the diagonal
    noise covariance, and K = M @ M.T + D is the full flux covariance.
    The stored ``base_M`` is the factor *before* absorption, with n pixel rows
    and k GP columns.
    The scorer accepts (batch, n) transmissions and returns (batch,) log densities.
    """
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested torch CUDA likelihood device is unavailable")

    def as_fp64(array: np.ndarray) -> torch.Tensor:
        # Own a contiguous copy of read-only or reversed NumPy views on the device.
        return torch.as_tensor(
            np.array(array, dtype=np.float64, order="C", copy=True), device=device
        )

    # These spectrum and GP arrays are shared by every profile in the scan.
    flux = as_fp64(prepared.flux)
    mean = as_fp64(assembled.mean)
    noise_variance = as_fp64(prepared.noise_variance)
    absorption_variance = as_fp64(assembled.absorption_variance)
    factor = np.asarray(assembled.factor, dtype=np.float64)
    n, k = factor.shape
    base_M = as_fp64(factor)
    identity = torch.eye(k, dtype=torch.float64, device=device)

    # Cache the products of GP columns once. Each profile supplies its own weights.
    products, indices = _upper_triangle_products(factor)
    column_products = as_fp64(products)
    symmetric_indices = torch.as_tensor(indices, device=device)

    @torch.inference_mode()
    def score(profiles: np.ndarray) -> np.ndarray:
        # Centre the flux and form the diagonal variance, as in the scalar call.
        # The mean scales with the transmission and the diagonal GP variance
        # with its square. The observational noise is added after absorption.
        absorption = torch.as_tensor(profiles, dtype=torch.float64, device=device)
        absorption_squared = absorption.square()
        y = flux - absorption * mean
        d = noise_variance + absorption_variance * absorption_squared

        # B = I + M.T @ (M / d[:, None]) for each profile. Each occurrence of M
        # contributes one factor of absorption, giving pixel weights absorption² / d.
        # B_upper holds the upper triangle of this update. Mirror it, then add I.
        B_upper = (absorption_squared / d) @ column_products
        B = B_upper.index_select(1, symmetric_indices)
        B = B.reshape(len(profiles), k, k) + identity
        try:
            L = torch.linalg.cholesky(B)
        except torch.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(str(exc)) from exc

        # The scalar routine forms C = B⁻¹ M.T D⁻¹ and then uses C @ y.
        # Compute that vector directly. With profiles stored as rows, multiplying
        # on the right by base_M gives one row of M.T @ (y / d) per profile.
        # Since B = L @ L.T, solve first with L and then with L.T. The solves
        # take (k, 1) columns per profile. C_y returns to (batch, k) row layout.
        Mt_D_inv_y = (y * absorption / d) @ base_M
        tmp = torch.linalg.solve_triangular(L, Mt_D_inv_y.unsqueeze(-1), upper=False)
        C_y = torch.linalg.solve_triangular(L.mT, tmp, upper=True).squeeze(-1)

        # Using B @ C_y = M.T @ (y / d), the scalar quadratic can be written as
        #   y.T @ K_inv_y = sum((y - M @ C_y)**2 / d) + sum(C_y**2).
        # This sum of squares avoids subtracting nearly equal terms. The first
        # sum runs over pixels and the second over the k coefficients.
        residual = y - absorption * (C_y @ base_M.mT)
        quadratic = (residual.square() / d).sum(dim=1) + C_y.square().sum(dim=1)

        # log det K = log det D + log det B. The diagonal of the Cholesky
        # factor gives log det B = 2 * sum(log(diag(L))) for each profile.
        diag_L = L.diagonal(dim1=1, dim2=2)
        log_det_K = d.log().sum(dim=1) + 2 * diag_L.log().sum(dim=1)
        log_density = -0.5 * (quadratic + log_det_K + n * _LOG_2PI)
        return log_density.cpu().numpy()

    return score


def _upper_triangle_products(factor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-pixel GP column products and the indices to restore symmetry.

    For rank two, the stored column pairs are (0, 0), (0, 1), (1, 1). After
    summing over pixels, indexing those three values with [0, 1, 1, 2]
    restores both rows of the symmetric matrix in row-major order.
    """
    k = factor.shape[1]
    rows, cols = np.triu_indices(k)
    products = factor[:, rows] * factor[:, cols]
    symmetric_indices = np.empty((k, k), dtype=np.int64)
    symmetric_indices[rows, cols] = symmetric_indices[cols, rows] = np.arange(len(rows))
    return products, symmetric_indices.ravel()
