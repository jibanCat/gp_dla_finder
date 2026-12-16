"""Batched FP64 Voigt absorption profiles on the likelihood device.

This is the forward model of :class:`gp_dla_finder.voigt.NumpyVoigtBackend`
evaluated with torch tensors, so a whole batch of absorber profiles can be built
on the device that scores them instead of one at a time on the host. It changes
where the profile is computed and how the Faddeeva function is evaluated. It
changes nothing else: the same atomic data, velocity definition, line sum,
exponential and line-spread function, in the same order, in float64.

Faddeeva function
-----------------
torch has no complex error function, so ``Re w(x + iy)`` is evaluated here. Only
the real part on a narrow strip above the real axis is needed, because the
Doppler width is fixed and the damping parameter of every Lyman line is small:
``y = gamma / (sqrt(2) sigma)`` is 4.7e-4 for Lyman-alpha and smaller for every
higher line. :func:`faddeeva_real` requires ``0 <= y <= FADDEEVA_MAX_Y`` and uses
two expansions.

``|x| < FADDEEVA_SWITCH`` (the Doppler core)
    A Taylor series in ``y`` about the real axis,
    ``w(x + iy) = sum_k (iy)^k w^(k)(x) / k!``, with
    ``w(x) = exp(-x^2) + 2i F(x) / sqrt(pi)`` and Dawson's integral ``F``.
    The derivatives follow from ``w' = -2 z w + 2i / sqrt(pi)``. This is the
    classical expansion of the Voigt function in powers of the damping
    parameter (Harris 1948, ApJ 108, 112). ``F`` uses Rybicki's exponentially
    convergent sampling series (Rybicki 1989, Computers in Physics 3, 85).

``|x| >= FADDEEVA_SWITCH`` (the damping wings)
    The asymptotic series ``w(z) ~ i / (sqrt(pi) z) sum_k (2k-1)!! / (2 z^2)^k``
    (Abramowitz & Stegun 7.1.23), summed in complex arithmetic. The real part
    is a sum of same-signed terms, so it keeps its *relative* accuracy however
    far into the wing the pixel lies. That is the property the profile needs:
    the optical depth multiplies ``Re w`` by up to 1e9.

Measured against 40-digit arithmetic for the first three and the last Lyman
line, the relative error of ``Re w`` is at most 5.4e-14 in the core and 7e-16 in
the wings. ``scipy.special.wofz`` measures 2.5e-14 and 1e-14 on the same points.
An absorption profile ``exp(-tau)`` therefore differs from the NumPy backend's
by far less than :data:`gp_dla_finder.voigt.BACKEND_AGREEMENT_ATOL`, which this
backend must pass before it is registered, like any other.

Scope
-----
The bound-free continuum (``include_lyman_limit``) is not implemented here, and
:class:`gp_dla_finder.config.Config` refuses that combination.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from .voigt import (
    C_CGS,
    GAMMAS_CGS,
    LEADING_CONSTANTS,
    MAX_LYMAN_LINES,
    PRODUCTION_KERNEL,
    SIGMA_CGS,
    TRANSITION_WAVELENGTHS,
    lsf_kernel,
)

if TYPE_CHECKING:
    from .config import Config
    from .gp.spectrum import PreparedSpectrum

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("The torch Voigt backend requires gp_dla_finder[torch]") from exc

#: ``|x|`` at which the evaluation changes from the Taylor series to the
#: asymptotic series. At 8 the two errors are balanced: below it the asymptotic
#: series cannot reach 1e-13 at any order, and above it the Taylor series loses
#: digits to the cancellation in ``1 - 2 x F(x)``, which grows as ``x^3``.
FADDEEVA_SWITCH: float = 8.0

#: Largest damping parameter the truncated Taylor series is valid for. The
#: neglected term is of relative order ``(2 |x| y)^7 / 7!``, below 1e-16 at
#: ``y = 1e-3``. Every Lyman line at the fixed Doppler width is below 5e-4.
FADDEEVA_MAX_Y: float = 1e-3

#: Terms of the asymptotic series. At ``|z| = 8`` the 18th term is 1e-18 of the
#: first and the series is still converging (its smallest term is near k = 64).
_ASYMPTOTIC_TERMS: int = 18

#: Step of Rybicki's sampling series for Dawson's integral. Its truncation error
#: is of order ``exp(-(pi / (2 h))^2)``, which is 7e-18 at h = 0.25.
_DAWSON_STEP: float = 0.25

_SQRT_PI: float = math.sqrt(math.pi)

#: Absorbers per kernel call on the CPU. The kernel's intermediate arrays hold
#: (absorbers, lines, pixels) complex doubles, about 90 kB per absorber, and a
#: production node runs one worker per core, so each worker has only its share
#: of the cache. Timed with 64 simultaneous copies on a 64-core EPYC 7763
#: (``parity/voigt_benchmark.py --cpu-absorbers-per-call``): 753, 353, 308, 735
#: and 3568 microseconds per profile at 1, 4, 16, 64 and 256 absorbers per
#: call, against 340 for the NumPy backend under the same load. A single
#: process is fastest near 64 (166 microseconds) and loses little at 16 (178).
#: A GPU has no such optimum, so CUDA batches are built in one call.
_CPU_ABSORBERS_PER_CALL: int = 16


def _dawson(x: torch.Tensor) -> torch.Tensor:
    """Dawson's integral ``F(x) = exp(-x^2) int_0^x exp(t^2) dt`` for ``|x| < 8``.

    Rybicki's series ``F(x) = sum_{n odd} exp(-(x - n h)^2) / (n sqrt(pi))``.
    The sum runs over every odd ``n`` whose Gaussian can exceed 1e-18 anywhere
    in the core, so the node set is fixed and the result is a smooth function
    of ``x`` with no branch on its value.
    """
    reach = FADDEEVA_SWITCH + 6.5  # exp(-6.5^2) = 4e-19
    last = int(math.ceil(reach / _DAWSON_STEP)) | 1
    nodes = torch.arange(-last, last + 1, 2, dtype=x.dtype, device=x.device)
    terms = torch.exp(-((x.unsqueeze(-1) - nodes * _DAWSON_STEP) ** 2)) / nodes
    return terms.sum(-1) / _SQRT_PI


def _core(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``Re w(x + iy)`` from the Taylor series in ``y``, through ``y^6``.

    With ``w = u + iv`` on the real axis, ``u = exp(-x^2)`` and
    ``v = 2 F(x) / sqrt(pi)``, the real part of ``(iy)^k w^(k) / k!`` takes
    ``u^(k)`` for even ``k`` and ``v^(k)`` for odd ``k``, with signs
    ``+ - - + + - -``. Both families obey ``f_(k+1) = -2 x f_k - 2 k f_(k-1)``;
    only ``v_1 = 2 / sqrt(pi) - 2 x v_0`` carries the inhomogeneous term.
    """
    u_previous, v_previous = torch.exp(-x * x), 2.0 / _SQRT_PI * _dawson(x)
    u, v = -2.0 * x * u_previous, 2.0 / _SQRT_PI - 2.0 * x * v_previous
    total = u_previous - y * v
    power = y
    for k, coefficient in enumerate((-1 / 2, 1 / 6, 1 / 24, -1 / 120, -1 / 720), 1):
        u, u_previous = -2.0 * x * u - 2.0 * k * u_previous, u
        v, v_previous = -2.0 * x * v - 2.0 * k * v_previous, v
        power = power * y
        total = total + coefficient * power * (v if k % 2 == 0 else u)
    return total


def _wing(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``Re w(x + iy)`` from the asymptotic series, by Horner's rule in ``1/z^2``."""
    inverse = torch.complex(x, y).reciprocal()
    inverse_squared = inverse * inverse
    coefficients = [1.0]
    for k in range(1, _ASYMPTOTIC_TERMS + 1):
        coefficients.append(coefficients[-1] * (2 * k - 1) / 2)
    series = torch.full_like(inverse, coefficients[-1])
    for coefficient in coefficients[-2::-1]:
        series = series.mul_(inverse_squared).add_(coefficient)
    # Re(i q s / sqrt(pi)) = -Im(q s) / sqrt(pi)
    return -(inverse * series).imag / _SQRT_PI


def faddeeva_real(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Real part of the Faddeeva function, ``Re w(x + iy)``, in float64.

    Parameters
    ----------
    x
        Real part of the argument; any finite value.
    y
        Imaginary part, broadcastable to ``x``. Must lie in
        ``[0, FADDEEVA_MAX_Y]``; the caller is responsible, because checking a
        device tensor would force a synchronisation on every batch.

    Returns
    -------
    torch.Tensor
        ``Re w`` with the shape of ``x``. Relative error at most ~6e-14.
    """
    y = y.expand_as(x)
    result = _wing(x, y)
    core = x.abs() < FADDEEVA_SWITCH
    # A few pixels per line lie in the Doppler core, so the costlier series is
    # evaluated on that subset only.
    result[core] = _core(x[core], y[core])
    return result


def _transmission(
    wavelengths: torch.Tensor,
    nhi: np.ndarray,
    z_abs: np.ndarray,
    num_lines: int,
) -> torch.Tensor:
    """Un-broadened ``exp(-tau)``: one row per absorber, one column per pixel.

    ``nhi`` (linear, cm^-2) and ``z_abs`` are host vectors with one entry per
    absorber; ``wavelengths`` are observed-frame angstroms on the target device.

    The operations and their order are those of
    :meth:`gp_dla_finder.voigt.NumpyVoigtBackend.absorption`. The velocity
    ``wavelength * multiplier - c`` cancels to a few parts in 1e5 near a line
    centre, so one unit in the last place of the multiplier moves the profile by
    up to ~1e-12. The multipliers are therefore formed on the host with exactly
    the reference's NumPy expression, and divisions by Python scalars are
    avoided on the device, where torch may replace them by a multiplication
    with the reciprocal.
    """
    if not 1 <= num_lines <= MAX_LYMAN_LINES:
        raise ValueError(
            f"num_lines must be in [1, {MAX_LYMAN_LINES}], got {num_lines}"
        )

    def on_device(array):
        return torch.as_tensor(
            np.array(array, dtype=np.float64), device=wavelengths.device
        )

    z_abs = np.asarray(z_abs, dtype=np.float64)
    multipliers = on_device(
        C_CGS / (TRANSITION_WAVELENGTHS[:num_lines] * (1 + z_abs[:, None])) / 1e8
    )
    # (absorber, line, pixel)
    velocity = wavelengths * multipliers.unsqueeze(-1) - C_CGS
    # NumPy divides the complex argument (velocity + i gamma) by the real width
    # sqrt(2) sigma by multiplying both parts by its reciprocal. Do the same,
    # so the Faddeeva arguments are bit-for-bit those of the NumPy backend.
    scale = 1.0 / (math.sqrt(2) * SIGMA_CGS)
    damping = on_device(GAMMAS_CGS[:num_lines] * scale).view(1, num_lines, 1)
    norm = on_device(math.sqrt(2 * math.pi) * SIGMA_CGS)
    voigt = faddeeva_real(velocity * scale, damping) / norm
    total = -on_device(LEADING_CONSTANTS[:num_lines]).view(1, num_lines, 1) * voigt
    return torch.exp(on_device(nhi).unsqueeze(-1) * total.sum(dim=1))


def _broaden(transmission: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Correlate each row with the LSF, keeping fully overlapped pixels.

    A fixed-order sum over the taps, like the reference C loop. The kernels are
    symmetric, so this equals the ``np.convolve(..., "valid")`` of the NumPy
    backend up to the order of seven additions.
    """
    width = transmission.shape[-1] - len(kernel) + 1
    broadened = kernel[0] * transmission[..., :width]
    for tap in range(1, len(kernel)):
        broadened = broadened + kernel[tap] * transmission[..., tap : tap + width]
    return broadened


class TorchVoigtBackend:
    """The NumPy backend's forward model with a torch Faddeeva function.

    :meth:`absorption` is the per-profile interface every backend has; it runs on
    the host and exists for the agreement gate and for callers that want one
    profile. Inference uses :func:`prepare_absorber_profiles`, which builds
    whole batches on the likelihood device.
    """

    name = "torch"

    def absorption(
        self,
        wavelengths: np.ndarray,
        nhi: float,
        z_dla: float,
        num_lines: int = 3,
        kernel: str = PRODUCTION_KERNEL,
        broadening: bool = True,
    ) -> np.ndarray:
        with torch.inference_mode():
            profile = _transmission(
                torch.as_tensor(np.array(wavelengths, dtype=np.float64)),
                np.array([nhi], dtype=np.float64),
                np.array([z_dla], dtype=np.float64),
                num_lines,
            )
            if broadening:
                taps = torch.as_tensor(np.array(lsf_kernel(kernel)))
                profile = _broaden(profile, taps)
        return profile[0].numpy()


def prepare_absorber_profiles(
    prepared: PreparedSpectrum, config: Config, *, joint: bool = False
) -> Callable[[np.ndarray, np.ndarray], torch.Tensor]:
    """Return a builder of likelihood-pixel transmissions for one spectrum.

    The builder takes redshifts and linear column densities of shape
    ``(absorbers, batch)`` and returns a ``(batch, pixels)`` float64 tensor on
    ``config.likelihood_device``: the product of the absorbers' transmissions,
    broadened by the LSF and reduced to the unmasked pixels of the search
    window. It is the batched form of ``gp.evidence._absorber_profile`` and of
    the composition in ``multi.multi_absorber_rungs``.

    ``joint`` selects one LSF convolution of the product. The default convolves
    each absorber separately and then multiplies, which is the historical
    multi-absorber forward model. The two agree for a single absorber.

    A batch of ``k``-absorber samples holds far fewer than ``k * batch``
    distinct absorbers, because the resampling of ``multi.multi_absorber_rungs``
    repeats the strong partners many times. Each distinct (redshift, column
    density) pair is built once and gathered into the samples that use it; the
    scalar path caches partner profiles for the same reason. A row depends on
    its own absorber only, so this changes the work and not the model.
    """
    device = config.likelihood_device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The requested torch CUDA Voigt device is unavailable")

    def on_device(array, dtype=torch.float64):
        return torch.as_tensor(np.array(array), dtype=dtype, device=device)

    # Shared by every profile of the spectrum.
    wavelengths = on_device(
        prepared.padded_wavelength if config.broadening else prepared.window_wavelength
    )
    kept = on_device(np.flatnonzero(prepared.mask_in_window), torch.int64)
    kernel = on_device(lsf_kernel(config.lsf_kernel)) if config.broadening else None
    num_lines = config.num_lines
    per_call = _CPU_ABSORBERS_PER_CALL if device == "cpu" else None

    def components(z_abs: np.ndarray, nhi: np.ndarray) -> torch.Tensor:
        """One row per absorber: its transmission, broadened unless ``joint``."""
        rows = []
        for start in range(0, len(z_abs), per_call or len(z_abs)):
            stop = len(z_abs) if per_call is None else start + per_call
            row = _transmission(
                wavelengths, nhi[start:stop], z_abs[start:stop], num_lines
            )
            if kernel is not None and not joint:
                row = _broaden(row, kernel)
            rows.append(row)
        return rows[0] if len(rows) == 1 else torch.cat(rows)

    @torch.inference_mode()
    def profiles(redshifts: np.ndarray, nhis: np.ndarray) -> torch.Tensor:
        absorbers, batch = np.shape(redshifts)
        if absorbers == 1:  # one-absorber samples are distinct grid points
            total = components(np.ravel(redshifts), np.ravel(nhis))
        else:
            pairs, sample = np.unique(
                np.stack((np.ravel(redshifts), np.ravel(nhis))),
                axis=1,
                return_inverse=True,
            )
            distinct = components(pairs[0], pairs[1])
            sample = on_device(sample.reshape(absorbers, batch), torch.int64)
            # Multiply in absorber order, as the scalar composition does.
            total = distinct.index_select(0, sample[0])
            for component in sample[1:]:
                total = total * distinct.index_select(0, component)
        if kernel is not None and joint:
            total = _broaden(total, kernel)
        return total.index_select(1, kept)

    return profiles
