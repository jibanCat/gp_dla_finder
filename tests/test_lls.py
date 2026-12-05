"""Independent H I continuum, instrumental response and Finder recovery checks."""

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
    multi_absorber_transmission,
)
from gp_dla_finder.finder import Finder, results_to_catalogue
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


@pytest.mark.parametrize("kernel", [BOSS_KERNEL, PRODUCTION_KERNEL])
@pytest.mark.parametrize("include_drop", [False, True])
def test_overlapping_screens_share_one_instrumental_response(kernel, include_drop):
    # The lower-redshift Ly-alpha coincides with the higher-redshift Ly-beta.
    high_z = 3.68
    redshifts = [(1 + high_z) * 1025.7223 / 1215.6701 - 1, high_z]
    columns = [1e18, 10**18.25]
    wave = np.arange(3500.0, 4900.0, 0.35)
    weights = lsf_kernel(kernel)
    components = []
    for column, redshift in zip(columns, redshifts, strict=True):
        profile = voigt_absorption(wave, column, redshift, broadening=False)
        if include_drop:
            profile *= reference_continuum(wave, redshift, column)
        components.append(profile)

    def detector(transmission):
        windows = np.lib.stride_tricks.sliding_window_view(transmission, weights.size)
        return windows @ weights

    joint = detector(components[0] * components[1])
    legacy = detector(components[0]) * detector(components[1])
    assert np.max(np.abs(joint - legacy)) > 1e-4
    cfg = Config.desi_y3(max_absorbers=2, include_lyman_limit=include_drop)
    assert cfg.resolved_multi_absorber_convolution == (
        "joint" if include_drop else "legacy"
    )
    for order, expected in (("joint", joint), ("legacy", legacy)):
        actual = multi_absorber_transmission(
            wave,
            columns,
            redshifts,
            kernel=kernel,
            include_lyman_limit=include_drop,
            convolution=order,
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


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


def build_test_grid(tmp_path, size, max_log_nhi):
    builder = Path(__file__).resolve().parents[1] / "tools" / "build_sample_grid.py"
    subprocess.run(
        [
            sys.executable,
            str(builder),
            "--name",
            "lls_fixture",
            "--num-samples",
            str(size),
            "--log-nhi",
            "17.2",
            str(max_log_nhi),
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    return load_sample_grid(path=tmp_path / "lls_fixture.npz")


def test_finder_recovers_injected_lls_on_grid(tmp_path):
    grid = build_test_grid(tmp_path, 32, 18.0)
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


@pytest.mark.parametrize("catalogue_format", ["json", "fits"])
def test_four_absorber_finder_recovers_injection_and_writes_catalogue(
    tmp_path, catalogue_format
):
    if catalogue_format == "fits":
        pytest.importorskip("astropy")
        from astropy.table import Table

        from gp_dla_finder.io.fits import read_catalogue_metadata, write_catalogue

    from gp_dla_finder.io.structured import (
        read_structured_results,
        write_structured_results,
    )

    grid = build_test_grid(tmp_path, 512, 20.5)
    cfg = Config(
        preset="four-absorber-injection",
        max_absorbers=4,
        experimental_multi_absorber=True,
        include_lyman_limit=True,
        filter_low_likelihood=False,
        seed=0,
        sample_grid=grid.name,
        num_samples=grid.num_samples,
        log_nhi_range=(17.2, 20.5),
        min_lambda=850.75,
        max_lambda=1250.0,
        lsf_kernel=BOSS_KERNEL,
        enable_tau_eb=False,
        prev_tau_0=0.0,
    )
    model = flat_model()
    wave = 10 ** (np.arange(35800, 38600) * cfg.pixel_spacing_dex)
    mask = np.zeros(wave.size, dtype=bool)
    mask[1000:1004] = True
    ivar = np.full_like(wave, 2500.0)
    blank = Spectrum(wave, np.ones_like(wave), ivar, 3.8, mask)
    prepared = prepare_spectrum(blank, model, cfg)
    zs = grid.sample_redshifts(*absorber_search_window(prepared, cfg))
    logs = grid.log_nhi_samples
    targets = [(3.13, 19.8), (3.35, 19.6), (3.57, 19.5), (3.71, 18.0)]
    indices = [
        np.argmin(((zs - z) / 0.015) ** 2 + ((logs - log_nhi) / 0.3) ** 2)
        for z, log_nhi in targets
    ]
    truth = np.column_stack((zs[indices], logs[indices]))
    transmission = np.ones_like(wave)
    for i in indices:
        transmission *= voigt_absorption(
            wave, grid.nhi_samples[i], zs[i], broadening=False
        )
        transmission *= reference_continuum(wave, zs[i], grid.nhi_samples[i])
    kernel = lsf_kernel(BOSS_KERNEL)
    half = kernel.size // 2
    flux = np.ones_like(wave)
    flux[half:-half] = (
        np.lib.stride_tricks.sliding_window_view(transmission, kernel.size) @ kernel
    )
    flux += np.random.default_rng(6486).normal(0.0, 0.02, wave.size)

    fit = Finder(cfg, model=model, grid=grid).run(
        Spectrum(wave, flux, ivar, 3.8, mask), targetid=4242
    )
    assert fit.completed and fit.ladder.complete
    assert list(fit.ladder.model_labels) == ["M0", "M1", "M2", "M3", "M4"]
    assert np.all(np.diff(fit.ladder.log_evidences) > 0)
    assert fit.ladder.selected_model == 4
    candidates = sorted(
        fit.absorber_candidates, key=lambda candidate: candidate.grid_z_abs
    )
    np.testing.assert_allclose(
        [(c.grid_z_abs, c.grid_log_nhi) for c in candidates], truth, rtol=0, atol=1e-12
    )
    assert [c.lls_edge_coverage for c in candidates] == [
        "red_only",
        "red_only",
        "both_sides",
        "both_sides",
    ]
    catalogue = results_to_catalogue([fit], detection_threshold=0.98)
    if catalogue_format == "fits":
        path = tmp_path / "four.fits"
        write_catalogue(path, catalogue)
        rows = Table.read(path, hdu="DLACAT")
        assert read_catalogue_metadata(path)["GPDLF_MAX_DLAS"] == 4
        assert len(set(rows["DLAID"])) == 4
        assert np.all(rows["TARGETID"] == 4242)
        recovered = sorted(zip(rows["Z_DLA"], rows["NHI"], strict=True))
    else:
        path = tmp_path / "four.json"
        write_structured_results(path, catalogue)
        payload = read_structured_results(path)
        assert payload["run"]["GPDLF_MAX_DLAS"] == 4
        (sightline,) = payload["spectra"]
        assert sightline["targetid"] == 4242 and sightline["n_absorbers"] == 4
        rungs = sightline["models"]
        assert [r["model_index"] for r in rungs] == list(range(5))
        assert all(r["evaluated"] for r in rungs)
        assert [r["model_index"] for r in rungs if r["selected"]] == [4]
        np.testing.assert_array_equal(
            [r["log_evidence"] for r in rungs], fit.ladder.log_evidences
        )
        assert all(row["model_index"] == 4 for row in sightline["absorbers"])
        recovered = sorted((row["z_dla"], row["nhi"]) for row in sightline["absorbers"])
    np.testing.assert_allclose(recovered, truth, rtol=0, atol=1e-12)
