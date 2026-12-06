"""Independent cross-section anchors, instrumental response and M1 recovery."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gp_dla_finder import (
    Config,
    GPModel,
    load_sample_grid,
    lyman_continuum_cross_section,
)
from gp_dla_finder.finder import Finder
from gp_dla_finder.gp.evidence import _absorber_profile, absorber_search_window
from gp_dla_finder.gp.spectrum import Spectrum, prepare_spectrum
from gp_dla_finder.voigt import (
    BOSS_KERNEL,
    PRODUCTION_KERNEL,
    available_backends,
    lsf_kernel,
    voigt_absorption,
)

# Independent vacuum wavelength from the NIST ASD H I ionization wavenumber.
EDGE = 911.7534634163922
# Kotelnikov & Milstein Eq. (5), with CODATA 2022 constants in cm.
SIGMA0 = (
    512 * math.pi**2 * 7.2973525643e-3 * (5.29177210544e-9) ** 2 / (3 * math.exp(4))
)


@pytest.mark.parametrize("z_abs", [0.0, 3.0])
def test_stobbe_cross_section_and_edge_limits(z_abs):
    rest = np.array(
        [
            EDGE / 2,
            800.0,
            np.nextafter(EDGE, 0),
            EDGE,
            np.nextafter(EDGE, np.inf),
            912.0,
        ]
    )
    halfway = math.exp(4 - math.pi) / (16 * (1 - math.exp(-2 * math.pi)))
    actual = lyman_continuum_cross_section(rest * (1 + z_abs), z_abs)
    np.testing.assert_allclose(
        actual / SIGMA0, [halfway, 0.7039970634130063, 1, 1, 0, 0], rtol=1e-11, atol=0
    )
    assert math.exp(-actual[3] / SIGMA0) == pytest.approx(math.exp(-1), abs=1e-14)


def reference_continuum(wave, z_abs, nhi):
    """Scalar oracle in photon-energy coordinates, independent of the vector code."""
    transmission = []
    for wavelength in wave:
        energy = (1 + z_abs) * EDGE / wavelength
        sigma = 0.0
        if energy == 1:
            sigma = SIGMA0
        elif energy > 1:
            k = math.sqrt(energy - 1)
            shape = math.exp(4 - 4 * math.atan(k) / k) / -math.expm1(-2 * math.pi / k)
            sigma = SIGMA0 * shape / energy**4
        transmission.append(math.exp(-nhi * sigma))
    return np.asarray(transmission)


@pytest.mark.parametrize("backend", available_backends())
@pytest.mark.parametrize("kernel", [BOSS_KERNEL, PRODUCTION_KERNEL])
def test_single_convolution_then_mask(kernel, backend):
    # Deliberately coarse grid: Ly-gamma and the edge share a kernel footprint.
    z, nhi = 3.0, 10**17.5
    wave = (972.5368 + np.arange(-8, 9) * 20.5) * (1 + z)
    raw_lines = voigt_absorption(
        wave, nhi, z, num_lines=3, backend=backend, broadening=False
    )
    raw = raw_lines * reference_continuum(wave, z, nhi)
    np.testing.assert_allclose(
        voigt_absorption(
            wave, nhi, z, backend=backend, broadening=False, include_lyman_limit=True
        ),
        raw,
        rtol=0,
        atol=1e-13,
    )
    weights = lsf_kernel(kernel)
    windows = np.lib.stride_tricks.sliding_window_view(raw, len(weights))
    expected = windows @ weights
    actual = voigt_absorption(
        wave, nhi, z, kernel=kernel, backend=backend, include_lyman_limit=True
    )
    assert actual.shape == (wave.size - 6,)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)

    # Use the Finder's actual preparation and masking path on a spectrum
    # with an additional normalisation band beyond the fitted pixels.
    model = flat_model()
    config = Config(
        preset="test-lls-mask",
        max_absorbers=1,
        min_lambda=851.0,
        max_lambda=1250,
        include_lyman_limit=True,
        lsf_kernel=kernel,
        voigt_backend=backend,
    )
    obs = np.r_[wave, 5800.0]
    mask = np.zeros(obs.size, dtype=bool)
    mask[7] = True
    spec = Spectrum(
        wavelength=obs,
        flux=np.ones(obs.size),
        ivar=np.ones(obs.size),
        mask=mask,
        z_qso=z,
    )
    prepared = prepare_spectrum(spec, model, config)
    padded = prepared.padded_wavelength
    raw_padded = voigt_absorption(padded, nhi, z, backend=backend, broadening=False)
    raw_padded *= reference_continuum(padded, z, nhi)
    manual = (
        np.lib.stride_tricks.sliding_window_view(raw_padded, len(weights)) @ weights
    )
    kept = prepared.window_wavelength != obs[7]
    np.testing.assert_array_equal(prepared.wavelength, prepared.window_wavelength[kept])
    np.testing.assert_allclose(
        _absorber_profile(prepared, config, z, nhi), manual[kept], rtol=0, atol=1e-13
    )


def flat_model():
    return GPModel(
        name="flat",
        rest_wavelengths=np.array([850.0, 1500.0]),
        mu=np.ones(2),
        M=np.zeros((2, 1)),
        log_omega=np.full(2, -20.0),
        log_c_0=-10.0,
        log_tau_0=-10.0,
        log_beta=1.0,
        normalization_min_lambda=1425.0,
        normalization_max_lambda=1475.0,
    )


def test_finder_recovers_injected_lls_on_grid(tmp_path):
    builder = Path(__file__).resolve().parents[1] / "tools" / "build_sample_grid.py"
    subprocess.run(
        [
            sys.executable,
            str(builder),
            "--name",
            "lls_fixture",
            "--num-samples",
            "32",
            "--log-nhi",
            "17.2",
            "18.0",
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    grid = load_sample_grid(path=tmp_path / "lls_fixture.npz")
    cfg = Config(
        preset="test-lls-injection",
        max_absorbers=1,
        num_samples=32,
        sample_grid=grid.name,
        log_nhi_range=(17.2, 18.0),
        min_lambda=850.75,
        num_lines=3,
        enable_tau_eb=False,
        prev_tau_0=0.0,
        broadening=False,
    )
    wave = np.arange(3800.0, 6901.0, 2.0)
    spec = Spectrum(
        wavelength=wave,
        flux=np.ones_like(wave),
        ivar=np.full_like(wave, 10_000.0),
        z_qso=3.598,
    )
    model = flat_model()
    prepared = prepare_spectrum(spec, model, cfg)
    zs = grid.sample_redshifts(*absorber_search_window(prepared, cfg))
    i = np.argmin(np.abs(zs - 3.4))
    z, nhi = zs[i], grid.nhi_samples[i]
    flux = voigt_absorption(wave, nhi, z, broadening=False) * reference_continuum(
        wave, z, nhi
    )
    flux[wave / (1 + spec.z_qso) > cfg.max_lambda] = 1.0
    injected = Spectrum(wavelength=wave, flux=flux, ivar=spec.ivar, z_qso=spec.z_qso)
    lines = Finder(cfg, model=model, grid=grid).run(injected)
    combined = Finder(
        cfg.replace(include_lyman_limit=True), model=model, grid=grid
    ).run(injected)
    assert lines.status == combined.status == "completed"
    (candidate,) = combined.absorber_candidates
    assert candidate.grid_z_abs == z
    assert candidate.lls_edge_coverage == "both_sides"
    assert combined.log_evidence_absorber > lines.log_evidence_absorber
    assert combined.log_bayes_factor > 0
