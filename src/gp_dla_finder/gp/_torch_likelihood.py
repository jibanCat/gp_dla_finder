"""Optional FP64 Gaussian log density for a batch of absorber transmissions."""

import math

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("The torch likelihood requires gp_dla_finder[torch]") from exc


def prepare_profile_likelihood(prepared, assembled, device):
    """Bind the fixed pixel arrays once for this scoring pass."""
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
    packed = tensor(base[:, rows] * base[:, cols])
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
    def score(profiles):
        transmission = torch.as_tensor(profiles, dtype=torch.float64, device=device)
        residual = flux - transmission * mean
        squared = transmission.square()
        variance = noise + omega * squared
        gram = ((squared / variance) @ packed).index_select(1, unpack)
        gram = gram.reshape(-1, rank, rank) + identity
        rhs = ((residual * transmission / variance) @ factor).unsqueeze(-1)
        try:
            lower = torch.linalg.cholesky(gram)
        except torch.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(str(exc)) from exc
        v = torch.linalg.solve_triangular(lower, rhs, upper=False)
        beta = torch.linalg.solve_triangular(lower.mT, v, upper=True).squeeze(-1)
        # This form of the Woodbury quadratic avoids subtracting two large norms.
        remaining = residual - transmission * (beta @ factor.mT)
        quadratic = (remaining.square() / variance).sum(1) + beta.square().sum(1)
        logdet = variance.log().sum(1) + 2 * lower.diagonal(dim1=1, dim2=2).log().sum(1)
        return (
            (-0.5 * (quadratic + logdet + pixels * math.log(2 * math.pi))).cpu().numpy()
        )

    return score
