"""Hydrogen ground-state bound-free absorption, in the absorber rest frame."""

import numpy as np

# NIST ASD H I ground-state ionization wavenumber (cm⁻¹) to vacuum Å.
LLS_EDGE_ANGSTROM = 1e8 / 109_678.77174307
HI_THRESHOLD_CM2 = 6.30431810271822e-18
LLS_PROFILE = "stobbe-hi-1s-v2"


def lyman_continuum_cross_section(wavelengths: np.ndarray, z_abs: float) -> np.ndarray:
    r"""H I 1s bound-free cross section in cm² at observed wavelengths in Å.

    The absorber edge is at `LLS_EDGE_ANGSTROM * (1 + z_abs)` Å. At the edge the
    function returns the threshold cross section. Redward it returns zero.
    Wavelength arrays can cover either side independently of any Finder window.

    Notes
    -----
    The NIST Atomic Spectra Database gives the ground-state ionization
    wavenumber of H I as 109678.77174307 cm⁻¹. Its reciprocal in vacuum
    is 911.7534634163922 Å. This calibrates the photon-energy threshold
    of the dipole profile: https://physics.nist.gov/cgi-bin/ASD/ie.pl?spectra=H+I.

    Let :math:`x=\lambda_{\rm obs}/[(1+z_{\rm abs})\lambda_0]` and
    :math:`k=\sqrt{1/x-1}`. In the nonrelativistic electric-dipole model
    with a fixed proton, the bound 1s to continuum p transition gives the
    Stobbe cross section for :math:`0<x<1`,

    .. math::

        \sigma=\sigma_0 x^4\frac{\exp(4-4\arctan(k)/k)}
                                     {1-\exp(-2\pi/k)}.

    Stobbe (1930), https://doi.org/10.1002/andp.19303990604.
    Shape: Nahar (2021), Eq. 28, https://doi.org/10.3390/atoms9040073.
    Normalization: Kotelnikov & Milstein (2019), Eq. 5,
    https://arxiv.org/pdf/1810.08071#page=3. Inserting the 2022 CODATA alpha
    and Bohr radius into :math:`2^9\pi^2\alpha a_0^2/[3\exp(4)]` gives
    :data:`HI_THRESHOLD_CM2`. The printed factor of 2^8 in Nahar Eq. 28
    gives half that paper's stated numerical threshold. Constants:
    https://physics.nist.gov/cuu/Constants/Table/allascii.txt.

    Historical comparison: Fumagalli et al. (2020), Sec. 3.1,
    https://arxiv.org/pdf/2009.03322#page=3; Prochaska et al. (2010),
    Eq. 1, https://arxiv.org/pdf/0912.0292#page=2. In the Kramers-Gaunt
    form (Nahar Eq. 4), the normalized shape is
    :math:`x^3 g_{\rm bf}(\nu)/g_{\rm bf}(\nu_0)`. Replacing the Gaunt
    factor by its edge value at every frequency gives the cubic shape.
    The upstream implementation adopts :math:`10^{-17.2}x^3` cm² on the
    ionizing side with a historical vacuum edge of 911.7641 Å:
    https://github.com/jibanCat/gpy_dla_detection/blob/5da483627a272dbd0b3b2da9fcba7816dda43d2b/gpy_dla_detection/voigt_lls.py#L254-L284.
    """
    wave = np.asarray(wavelengths, dtype=np.float64)
    edge = LLS_EDGE_ANGSTROM * (1.0 + float(z_abs))
    if not np.isfinite(edge) or edge <= 0:
        raise ValueError("z_abs must give a finite, positive observed Lyman limit")
    if np.any(~np.isfinite(wave)) or np.any(wave <= 0):
        raise ValueError("wavelengths must be finite and positive")

    sigma = np.zeros_like(wave)
    sigma[wave == edge] = HI_THRESHOLD_CM2
    blue = wave < edge
    w = wave[blue]
    # eta = 1/k. Form it from the wavelength difference to retain the last
    # resolvable pixel below threshold; expm1 handles the high-energy limit.
    eta = np.sqrt(w) / np.sqrt(edge - w)
    sigma[blue] = (
        HI_THRESHOLD_CM2
        * (w / edge) ** 4
        * np.exp(4.0 - 4.0 * eta * np.arctan2(1.0, eta))
        / -np.expm1(-2.0 * np.pi * eta)
    )
    return sigma
