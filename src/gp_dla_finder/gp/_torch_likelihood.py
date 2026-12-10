"""Batched FP64 counterpart of `gp.likelihood.log_mvnpdf_low_rank`."""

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
    """Return one log density per row in a (batch, pixels) array of transmissions.

    For a transmission a, the scalar kernel takes mean a*mu, factor U = diag(a) M
    and diagonal d = noise + a²*omega, where M has shape (pixels, rank).
    For residual r = y - a*mu, both kernels evaluate log N(r; 0, K),
    where K = D + U U.T, D = diag(d), B = I + U.T D⁻¹ U and L = cholesky(B).
    The batch shares M across all transmissions in this scoring pass.
    """
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested torch CUDA likelihood device is unavailable")

    def tensor(array):
        # Prepared spectra may contain read-only views or negative strides.
        return torch.as_tensor(
            np.array(array, dtype=np.float64, order="C", copy=True), device=device
        )

    base = np.asarray(assembled.factor, dtype=np.float64)
    pixels, rank = base.shape
    rows, cols = np.triu_indices(rank)
    # Store M[p,i]*M[p,j] once per pixel and upper-triangle entry of B.
    factor_products = tensor(base[:, rows] * base[:, cols])
    lookup = np.empty((rank, rank), dtype=np.int64)
    lookup[rows, cols] = lookup[cols, rows] = np.arange(len(rows))
    unpack = torch.as_tensor(lookup.ravel(), device=device)
    identity = torch.eye(rank, dtype=torch.float64, device=device)
    factor = tensor(base)
    flux, mean = tensor(prepared.flux), tensor(assembled.mean)
    noise, omega = (
        tensor(prepared.noise_variance),
        tensor(assembled.absorption_variance),
    )

    @torch.inference_mode()
    def score(profiles: np.ndarray) -> np.ndarray:
        transmission = torch.as_tensor(profiles, dtype=torch.float64, device=device)
        residual = flux - transmission * mean
        squared = transmission.square()
        d = noise + omega * squared
        # Weight by a²/d, then expand the upper triangle to each full rank-by-rank B.
        B = ((squared / d) @ factor_products).index_select(1, unpack)
        B = B.reshape(transmission.shape[0], rank, rank) + identity
        rhs = ((residual * transmission / d) @ factor).unsqueeze(-1)
        try:
            L = torch.linalg.cholesky(B)
        except torch.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(str(exc)) from exc
        v = torch.linalg.solve_triangular(L, rhs, upper=False)
        beta = torch.linalg.solve_triangular(L.mT, v, upper=True).squeeze(-1)
        # beta = B⁻¹ U.T D⁻¹ r. The scalar r.T K⁻¹ r equals the sum of squares
        # ||r - U beta||² weighted by 1/d, plus ||beta||².
        remaining = residual - transmission * (beta @ factor.mT)
        quadratic = (remaining.square() / d).sum(1) + beta.square().sum(1)
        log_det_K = d.log().sum(1) + 2 * L.diagonal(dim1=1, dim2=2).log().sum(1)
        return (-0.5 * (quadratic + log_det_K + pixels * _LOG_2PI)).cpu().numpy()

    return score
