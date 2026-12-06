"""Run the upstream DESI selector and final catalogue writer on the same coadded flux.

Executed explicitly in catalogue-io CI with a pinned, read-only upstream checkout.
The fixture supplies the GP and regenerated grid to both programs. It adapts
file I/O and prior counts; the upstream selection, early stops, local widths
and row writer all execute. No survey data or historical RNG state is required.
"""

import inspect
import logging
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import h5py
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from gp_dla_finder import (
    Config,
    load_model,
    load_prior,
    load_sample_grid,
    voigt_absorption,
)
from gp_dla_finder.finder import Finder, results_to_catalogue
from gp_dla_finder.gp.evidence import absorber_search_window, assemble_model
from gp_dla_finder.gp.spectrum import Spectrum, prepare_spectrum
from gp_dla_finder.io.fits import write_legacy_catalogue
from gp_dla_finder.io.structured import structured_payload

REFERENCE_COMMIT = "d5b306e6e2c8d89cdb38a6201b690557f2798f28"
TARGETID = 6486
SKY = (123.4, 11.2)


class PriorCounts:
    """Supply the DESI prior interface from the package's counts-equivalent table."""

    def __init__(self, increase):
        self.increase = increase
        self.prior = load_prior()

    def less_ind(self, z):
        return self.prior.counts(z, self.increase)

    def __reduce__(self):
        return type(self), (self.increase,)


def make_spectrum(case, config, model, grid):
    wave = 10 ** (np.arange(35800, 38600) * config.pixel_spacing_dex)
    z_qso = 3.8
    ivar = np.full(wave.size, 2500.0)
    flux = np.ones_like(wave)
    prepared = prepare_spectrum(Spectrum(wave, flux, ivar, z_qso), model, config)
    gp = assemble_model(prepared, model, config)
    zs = grid.sample_redshifts(*absorber_search_window(prepared, config))
    injections = [(3.03, 20.85), (3.22, 20.90), (3.41, 20.90), (3.67, 21.00)]
    if case == "one":
        injections = injections[1:2]
    elif case == "null":
        injections = []
    profile = np.ones_like(gp.mean)
    for z, column in injections:
        i = np.argmin(
            ((zs - z) / 0.006) ** 2 + ((grid.log_nhi_samples - column) / 0.12) ** 2
        )
        profile *= voigt_absorption(
            prepared.padded_wavelength,
            grid.nhi_samples[i],
            zs[i],
            num_lines=3,
            kernel=config.lsf_kernel,
        )
    rest = wave / (1 + z_qso)
    window = (rest >= config.min_lambda) & (rest <= config.max_lambda)
    flux[window] = gp.mean * profile
    flux += np.random.default_rng(6486).normal(0, 0.02, wave.size)
    return Spectrum(wave, flux, ivar, z_qso)


def reference_modules(monkeypatch, spectrum, targetid):
    ref = Path(os.environ["GP_DLA_FINDER_REFERENCE"]).resolve()
    sha = subprocess.check_output(
        ["git", "-C", str(ref), "rev-parse", "HEAD"], text=True
    ).strip()
    assert sha == REFERENCE_COMMIT
    monkeypatch.syspath_prepend(str(ref))

    # The fixture already has one coadded BRZ band. Any attempt to resample or
    # fetch an instrument file would exercise a different case and must fail.
    def unused(*args, **kwargs):
        raise AssertionError("unexpected file access or camera resampling")

    coadd = SimpleNamespace(
        wave={"brz": spectrum.wavelength.copy()},
        flux={"brz": spectrum.flux[None, :].copy()},
        ivar={"brz": spectrum.ivar[None, :].copy()},
        mask={"brz": spectrum.mask[None, :].copy()},
        fibermap=Table({"TARGETID": [targetid]}),
    )

    def read_spectra(path, targetids, skip_hdus):
        assert list(targetids) == [targetid]
        return coadd

    desi = ModuleType("desispec")
    desi.io = ModuleType("desispec.io")
    desi.io.read_spectra = read_spectra
    coaddition = ModuleType("desispec.coaddition")
    coaddition.coadd_cameras = lambda data: data
    coaddition.resample_spectra_lin_or_log = unused
    interpolation = ModuleType("desispec.interpolation")
    interpolation.resample_flux = unused
    log = ModuleType("desiutil.log")
    log.log = logging.getLogger("upstream-desi")
    for module in (
        desi,
        desi.io,
        coaddition,
        interpolation,
        ModuleType("desiutil"),
        log,
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    # fitsio is only used by the upstream fallback that reads resolution files.
    # Installation with the desi extra provides it in CI.
    try:
        import fitsio  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "fitsio", ModuleType("fitsio"))

    import dlasearch
    import run_bayes_select
    from gpy_dla_detection import dla_gp, voigt

    # Pass fresh inputs to the upstream reader for each parametrized case.
    monkeypatch.setattr(dlasearch, "desispec", desi)
    monkeypatch.setattr(dla_gp, "voigt_absorption", voigt.voigt_absorption)
    # Workers inherit the scoped DESI kernel patch and the in-memory I/O adapter.
    pool = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    monkeypatch.setattr(dla_gp.concurrent.futures, "ProcessPoolExecutor", pool)
    return dlasearch, run_bayes_select, voigt


def run_reference(
    tmp_path,
    monkeypatch,
    spec,
    config,
    model,
    grid,
    *,
    targetid=TARGETID,
    coordinates=SKY,
    prior_files=None,
    workers=2,
    snapshot=None,
):
    survey, pipeline, voigt = reference_modules(monkeypatch, spec, targetid)
    from gpy_dla_detection.set_parameters import Parameters

    # Upstream NumPy uses BOSS by default; use the production C kernel weights.
    # Pinned upstream ctypes_voigt.c instrument_profile. The Python reference
    # uses its own Voigt implementation and these production DESI coefficients.
    wing = [
        4.359382001258239556e-06,
        3.257925674795976966e-03,
        1.726040252342891379e-01,
    ]
    monkeypatch.setattr(
        voigt,
        "instrument_profile",
        np.array([*wing, 6.482673794178271942e-01, *reversed(wing)]),
    )
    if prior_files is None:
        counts = PriorCounts(config.prior_z_qso_increase)
        monkeypatch.setattr(pipeline, "PriorCatalog", lambda *args, **kwargs: counts)
        prior_files = ("", "", "")
    if snapshot is not None:
        from gpy_dla_detection import dla_gp

        process = pipeline.process_single_spectrum
        resample = dla_gp.searchsorted_method
        draws = []

        def observe_draw(*args, **kwargs):
            indices = resample(*args, **kwargs)
            draws.append(indices.copy())
            return indices

        def observe_fit(*args, **kwargs):
            process(*args, **kwargs)
            gp = inspect.signature(process).bind(*args, **kwargs).arguments["dla_gp"]
            snapshot(gp, draws)

        monkeypatch.setattr(dla_gp, "searchsorted_method", observe_draw)
        monkeypatch.setattr(pipeline, "process_single_spectrum", observe_fit)
    model_path, grid_path = tmp_path / "model.h5", tmp_path / "grid.h5"
    with h5py.File(model_path, "w") as handle:
        for field in (
            "rest_wavelengths",
            "mu",
            "M",
            "log_omega",
            "log_c_0",
            "log_tau_0",
            "log_beta",
            "normalization_min_lambda",
            "normalization_max_lambda",
        ):
            handle[field] = getattr(model, field)
    params = Parameters(
        normalization_min_lambda=1425,
        normalization_max_lambda=1475,
        min_lambda=config.min_lambda,
        max_lambda=config.max_lambda,
        k=model.rank,
        num_lines=3,
        num_forest_lines=31,
        num_dla_samples=50000,
        uniform_min_log_nhi=config.log_nhi_range[0],
        uniform_max_log_nhi=config.log_nhi_range[1],
    )
    with h5py.File(grid_path, "w") as handle:
        for field in ("offset_samples", "log_nhi_samples", "nhi_samples"):
            handle[field] = getattr(grid, field)[:, None]
        for field, value in (
            ("alpha", params.alpha),
            ("fit_min_log_nhi", params.fit_min_log_nhi),
            ("uniform_min_log_nhi", 17.2),
            ("uniform_max_log_nhi", 22.5),
        ):
            handle[field] = [[value]]
    holder = pipeline.DLAHolder(
        learned_file=str(model_path),
        catalog_name=str(prior_files[0]),
        los_catalog=str(prior_files[1]),
        dla_catalog=str(prior_files[2]),
        dla_samples_file=str(grid_path),
        sub_dla_samples_file="",
        params=params,
        params_subdla=params,
        min_z_separation=3000.0,
        prev_tau_0=config.prev_tau_0,
        prev_beta=config.prev_beta,
        max_dlas=4,
        single_absorber_model=True,
        enable_tau_eb=True,
        tau_eb_objective="null",
        early_stop_mode="baseline",
        filter_low_likelihood=True,
        filter_n_initial_floor=5000,
        max_workers=workers,
        batch_size=1250,
        figure_dir=str(tmp_path),
    )
    sky = Table(
        {
            "TARGETID": [targetid],
            "TARGET_RA": [coordinates[0]],
            "TARGET_DEC": [coordinates[1]],
            "Z": [spec.z_qso],
        }
    )
    # The reference draws with process-global np.random.rand. Restore its state.
    state = np.random.get_state()  # noqa: NPY002
    try:
        np.random.seed(config.seed)  # noqa: NPY002
        rows = survey.process_spectra_group(
            str(tmp_path / "coadd-fixture.fits"), sky, holder
        )
    finally:
        np.random.set_state(state)  # noqa: NPY002
    return holder.results, rows


@pytest.mark.parametrize(
    ("case", "last_evaluated", "selected"),
    [("null", 1, 0), ("one", 3, 2), ("four", 4, 4)],
)
def test_desi_filter_ladder_and_final_catalogue(
    tmp_path, monkeypatch, case, last_evaluated, selected
):
    config = Config.desi_y3(
        max_absorbers=4, experimental_multi_absorber=True, filter_low_likelihood=True
    )
    model, grid = load_model(), load_sample_grid(config.sample_grid)
    spectrum = make_spectrum(case, config, model, grid)
    ref, ref_rows = run_reference(tmp_path, monkeypatch, spectrum, config, model, grid)
    result = Finder(config, model=model, grid=grid).run(spectrum, targetid=TARGETID)
    assert result.completed
    ladder = result.ladder
    evidences = np.r_[ref["log_likelihoods_no_dla"][0], ref["log_likelihoods_dla"][0]]
    probs = ref["model_posteriors"][0]
    np.testing.assert_allclose(ladder.log_evidences, evidences, rtol=0, atol=1e-6)
    finite = np.isfinite(evidences)
    np.testing.assert_array_equal(finite, np.arange(5) <= last_evaluated)
    assert ladder.selected_model == int(np.nanargmax(probs)) == selected
    np.testing.assert_allclose(
        np.asarray(ladder.model_posteriors)[finite],
        probs[finite],
        rtol=1e-6,
        atol=1e-10,
    )
    assert result.screening_n_evaluated == result.n_evaluated == 5000
    assert result.provenance["parameter_error_method"] == "desi_m1_local_rms"

    cat = results_to_catalogue(
        [result], detection_threshold=0.0, sky_coordinates={TARGETID: SKY}
    )
    payload = structured_payload(cat)
    assert "desi_m1_local_rms" in cat.run["GPDLF_EXPERIMENTAL"].split(",")
    models = payload["spectra"][0]["models"]
    assert [row["evaluated"] for row in models] == finite.tolist()
    for row, is_finite in zip(models, finite, strict=True):
        assert (row["log_evidence"] is not None) == is_finite
    with fits.open(write_legacy_catalogue(tmp_path / "ours.fits", cat)) as hdus:
        table = hdus[1].data
        assert hdus[1].header["GPDLFERR"] == "desi_m1_local_rms"
        assert len(table) == len(ref_rows) == selected
        if selected:
            assert table.names == ref_rows.colnames
        for actual, expected in zip(table, ref_rows, strict=True):
            for name in table.names:
                if name in ("TARGETID", "DLAID", "DLAFLAG"):
                    assert actual[name] == expected[name]
                elif name in ("LOGP_DLA", "LOGP_NULL"):
                    assert actual[name] == pytest.approx(
                        expected[name], rel=0, abs=1e-6
                    )
                elif name in ("Z_DLA_ERR", "NHI_ERR"):
                    assert actual[name] == pytest.approx(
                        expected[name], rel=1e-6, abs=1e-12
                    )
                else:
                    assert actual[name] == pytest.approx(
                        expected[name], rel=0, abs=1e-10
                    )
