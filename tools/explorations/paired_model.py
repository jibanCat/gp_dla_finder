"""Approved PR5 paired fixed-count generative model at 605818d (no fitter).

Put the pinned checkout root and its src directory on PYTHONPATH. The grid
builder supplies the published nodes. Only truth generation uses classes.
"""

import math
from bisect import bisect_right

import numpy as np
from scipy.integrate import cumulative_simpson, quad
from scipy.interpolate import PchipInterpolator
from tools.build_sample_grid import LOGF_NODES, LOGNHI_NODES

from gp_dla_finder import Config, load_model, multi_absorber_transmission
from gp_dla_finder.gp.evidence import assemble_model
from gp_dla_finder.gp.spectrum import Spectrum, prepare_spectrum

SUPPORT = (17.2, 22.5)
CLASSES = {"LLS": (17.2, 19.0), "sub-DLA": (19.0, 20.3), "DLA": (20.3, 22.5)}
# Sobol pilots, MCMC and the old held-out cohort have separate RNG namespaces.
SIM_ROOT = 2026121401


class Prior:
    """Continuous density per dex, with bounded scalar logpdf and inverse CDF."""

    def __init__(self, flat=False):
        self.flat = bool(flat)
        self._width = SUPPORT[1] - SUPPORT[0]
        self._knots = LOGNHI_NODES.tolist()
        spline = PchipInterpolator(LOGNHI_NODES, LOGF_NODES)
        self._coefs = spline.c.T.tolist()
        # Include every spline break, clipping point and class boundary. The
        # normalizer uses adaptive quadrature independently of the inverse CDF.
        self._breaks = sorted(
            {
                *SUPPORT,
                19.0,
                20.3,
                *(x for x in self._knots if SUPPORT[0] < x < SUPPORT[1]),
            }
        )
        self._norm = sum(
            quad(self._raw, a, b, epsabs=1e-14, epsrel=1e-13)[0]
            for a, b in zip(self._breaks[:-1], self._breaks[1:], strict=True)
        )
        if not self.flat:
            grid = np.unique(
                np.concatenate(
                    [
                        np.linspace(a, b, 2049)
                        for a, b in zip(
                            self._breaks[:-1], self._breaks[1:], strict=True
                        )
                    ]
                )
            )
            raw = np.power(
                10.0, spline(np.minimum(grid, self._knots[-1])) + grid
            ) * math.log(10.0)
            density = 0.97 * raw / self._norm + 0.03 / self._width
            cumulative = cumulative_simpson(density, x=grid, initial=0.0)
            self.integration_error = float(abs(cumulative[-1] - 1.0))
            if self.integration_error > 1e-10 or not np.all(np.diff(cumulative) > 0):
                raise ArithmeticError(
                    "Inverse-CDF grid failed normalization or monotonicity"
                )
            cumulative /= cumulative[-1]
            self._inverse = PchipInterpolator(cumulative, grid)
            self._cdf = PchipInterpolator(grid, cumulative)
        else:
            self.integration_error = 0.0

    def _raw(self, h):
        x = min(self._knots[-1], max(self._knots[0], h))
        i = min(len(self._knots) - 2, bisect_right(self._knots, x) - 1)
        dx = x - self._knots[i]
        a, b, c, d = self._coefs[i]
        logf = ((a * dx + b) * dx + c) * dx + d
        return 10.0 ** (logf + h) * math.log(10.0)

    def logpdf(self, h):
        if not SUPPORT[0] <= h <= SUPPORT[1]:
            return -math.inf
        if self.flat:
            return -math.log(self._width)
        return math.log(0.97 * self._raw(h) / self._norm + 0.03 / self._width)

    def ppf(self, u):
        u = np.asarray(u, dtype=float)
        if np.any(~np.isfinite(u) | (u < 0) | (u > 1)):
            raise ValueError("Prior inverse CDF requires probabilities in [0,1]")
        result = SUPPORT[0] + self._width * u if self.flat else self._inverse(u)
        return np.where(u == 1.0, SUPPORT[1], np.where(u == 0.0, SUPPORT[0], result))

    def cdf(self, h):
        x = np.clip(np.asarray(h, dtype=float), *SUPPORT)
        return (x - SUPPORT[0]) / self._width if self.flat else self._cdf(x)

    def check(self):
        probabilities = np.r_[0.0, 1e-6, np.arange(1, 20) / 20.0, 1.0 - 1e-6, 1.0]
        quantiles = self.ppf(probabilities)

        def integral(h):
            return quad(
                lambda x: math.exp(self.logpdf(x)),
                SUPPORT[0],
                h,
                points=[x for x in self._breaks if SUPPORT[0] < x < h],
                epsabs=1e-12,
                epsrel=1e-12,
            )[0]

        max_error = float(
            np.max(
                np.abs(
                    [
                        integral(h) - u
                        for h, u in zip(quantiles, probabilities, strict=True)
                    ]
                )
            )
        )
        normalization = integral(SUPPORT[1])
        if max_error > 1e-9 or abs(normalization - 1.0) > 1e-10:
            raise ArithmeticError("Prior CDF failed independent quadrature check")
        return {
            "flat": self.flat,
            "integrated_pdf": normalization,
            "raw_normalization": self._norm,
            "tabulated_cdf_normalization_error": self.integration_error,
            "max_quantile_cdf_error": max_error,
            "n_quantiles_checked": len(probabilities),
        }


def bounds(k, edge=False):
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= 4:
        raise ValueError("k must be an integer in [1,4]")
    low, high = (3.53, 3.60) if edge else (3.20, 3.25 if k == 1 else 3.270)
    edges = np.linspace(low, high, k + 1)
    b = np.empty((2 * k, 2))
    b[::2] = np.column_stack([edges[:-1], edges[1:]])
    b[1::2] = SUPPORT
    return b


def model(edge=False):
    """Same full DESI mock pixel grid as budget_full; specify 1/S² per fit."""
    cfg = Config.desi_y3(max_absorbers=1, min_lambda=850.75 if edge else 911.75)
    low = int(np.ceil(np.log10(3600.0) / cfg.pixel_spacing_dex))
    high = int(np.floor(np.log10(9800.0) / cfg.pixel_spacing_dex))
    wave = 10 ** (np.arange(low, high + 1) * cfg.pixel_spacing_dex)
    template = Spectrum(wave, np.ones(wave.size), np.full(wave.size, 25.0), 3.8)
    trained = load_model()
    pixels = prepare_spectrum(template, trained, cfg)
    if (
        pixels.normalization_median != 1.0
        or pixels.diagnostics["n_normalisation_pixels"] == 0
    ):
        raise ValueError("Expected fixed unit-normalization template")
    return cfg, pixels, assemble_model(pixels, trained, cfg)


def simulate(k, trial, prior, model, *, edge=False, continuum=False, classes=None):
    """Return truth, absorbed latent flux, unit detector noise, and tuple attempts.

    All five S/N views use these same four return values. Edge and matched
    lines-only controls on the extended grid differ only in transmission.
    """
    b = bounds(k, edge)
    cfg, pix, gp = model
    if cfg.min_lambda != (850.75 if edge else 911.75):
        raise ValueError("Grid and edge-panel flag disagree")
    labels = tuple(classes) if classes is not None else ()
    if classes is not None and (
        len(labels) != k or any(label not in CLASSES for label in labels)
    ):
        raise ValueError("Provide one supported class label per absorber")
    if not isinstance(trial, (int, np.integer)) or trial < 0:
        raise ValueError("Trial must be a nonnegative integer")
    label_codes = [list(CLASSES).index(label) + 1 for label in labels]
    # Absence of the continuum flag from this key is intentional. Each stream
    # uses an explicit spawn key so changing tuple rejection cannot change noise.
    entropy = [SIM_ROOT, int(k), int(trial), int(prior.flat), int(edge), *label_codes]

    def rng(stream):
        return np.random.default_rng(
            np.random.SeedSequence(entropy, spawn_key=(stream,))
        )

    param_rng = rng(0)
    if labels:
        low, high = np.array([CLASSES[label] for label in labels]).T
        p_lo, p_hi = prior.cdf(low), prior.cdf(high)
    else:
        p_lo, p_hi = 0.0, 1.0
    proposals = 0
    truth = np.empty(2 * k)
    while True:
        truth[::2] = param_rng.uniform(b[::2, 0], b[::2, 1])
        truth[1::2] = prior.ppf(param_rng.uniform(p_lo, p_hi, size=k))
        if labels:
            truth[1::2] = np.clip(
                truth[1::2],
                low,
                np.where(high < SUPPORT[1], np.nextafter(high, low), high),
            )
        proposals += 1
        if np.all(truth[::2] < b[::2, 1]) and np.all(
            np.diff(truth[::2]) >= cfg.min_z_separation
        ):
            break
    transmission = multi_absorber_transmission(
        pix.padded_wavelength,
        10 ** truth[1::2],
        truth[::2],
        cfg.num_lines,
        kernel=cfg.lsf_kernel,
        convolution="joint",
        include_lyman_limit=continuum,
    )[pix.mask_in_window]
    unabsorbed = (
        gp.mean
        + gp.factor @ rng(1).normal(size=gp.rank)
        + np.sqrt(gp.absorption_variance) * rng(2).normal(size=pix.n_pixels)
    )
    return truth, transmission * unabsorbed, rng(3).normal(size=pix.n_pixels), proposals
