"""The torch Voigt backend: its Faddeeva function, its gate, and its batches.

Three claims are tested, in increasing distance from the arithmetic:

* :func:`gp_dla_finder._torch_voigt.faddeeva_real` computes ``Re w(x + iy)`` to
  about 1e-13 relative, against 50-digit values and against SciPy, on both
  sides of the point where its two expansions meet;
* the backend is registered through the same agreement gate as a compiled
  backend, and its profiles sit far inside that gate;
* the batched profiles inference uses equal the host composition they replace,
  and the evidence ladder built from them agrees with the NumPy backend.

Set ``GPDLA_TEST_DEVICE=cuda`` to run the device-side tests on a GPU.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from scipy.special import wofz

torch = pytest.importorskip("torch")

from gp_dla_finder import voigt as V  # noqa: E402
from gp_dla_finder._torch_voigt import (  # noqa: E402
    FADDEEVA_MAX_Y,
    FADDEEVA_SWITCH,
    faddeeva_real,
    prepare_absorber_profiles,
)
from gp_dla_finder.config import Config  # noqa: E402

DEVICE = os.environ.get("GPDLA_TEST_DEVICE", "cpu")

#: Damping parameters ``gamma / (sqrt(2) sigma)`` of the first and last Lyman
#: line, and the largest value the series is specified for.
Y_LYMAN_ALPHA = 0.000471703688149437
Y_LYMAN_31 = 7.21813894177081e-08

#: ``(x, y, Re w(x + iy))`` from ``exp(-z^2) erfc(-iz)`` in 50-digit arithmetic
#: (mpmath), printed to 20 digits. The points straddle the switch at |x| = 8.
FIFTY_DIGIT_VALUES = [
    (0.0, Y_LYMAN_ALPHA, 0.99946796181069067612),
    (0.3, Y_LYMAN_ALPHA, 0.9134893515758060633),
    (1.0, Y_LYMAN_ALPHA, 0.36791989580264488264),
    (2.5, Y_LYMAN_ALPHA, 0.0019918819735317159288),
    (4.0, Y_LYMAN_ALPHA, 0.000018626692540089804409),
    (6.0, Y_LYMAN_ALPHA, 7.7243084715818939832e-6),
    (7.5, Y_LYMAN_ALPHA, 4.863358186091337864e-6),
    (7.999999, Y_LYMAN_ALPHA, 4.2597782209687681002e-6),
    (8.0, Y_LYMAN_ALPHA, 4.2597771295832271514e-6),
    (8.000001, Y_LYMAN_ALPHA, 4.2597760381981102288e-6),
    (12.0, Y_LYMAN_ALPHA, 1.8677210678153993385e-6),
    (60.0, Y_LYMAN_ALPHA, 7.3955908907452828329e-8),
    (4000.0, Y_LYMAN_ALPHA, 1.6633145770293004007e-11),
    (-3.0, Y_LYMAN_ALPHA, 0.00016046861084701613309),
    (0.0, Y_LYMAN_31, 0.9999999185520291392),
    (1.0, Y_LYMAN_31, 0.36787944737443794054),
    (4.0, Y_LYMAN_31, 1.1536826192425379351e-7),
    (6.0, Y_LYMAN_31, 1.1819950638712802317e-9),
    (7.999999, Y_LYMAN_31, 6.5184292482326161159e-10),
    (8.000001, Y_LYMAN_31, 6.5184259080971877826e-10),
    (4000.0, Y_LYMAN_31, 2.5452494908343519719e-15),
    (0.0, FADDEEVA_MAX_Y, 0.9988726200811514086),
    (4.0, FADDEEVA_MAX_Y, 0.000039362080505906571918),
    (7.999999, FADDEEVA_MAX_Y, 9.0306229804131342001e-6),
    (8.000001, FADDEEVA_MAX_Y, 9.0306183529941516104e-6),
    (4000.0, FADDEEVA_MAX_Y, 3.5261852277531422433e-11),
]

GRID = [(z, n) for z in (2.0, 2.6, 3.4) for n in (17.2, 19.0, 20.3, 22.0, 23.0)]
PROBE = np.linspace(3600.0, 6000.0, 512)


def _faddeeva(x, y):
    x = torch.as_tensor(np.atleast_1d(x), dtype=torch.float64, device=DEVICE)
    return faddeeva_real(x, torch.tensor(y, dtype=torch.float64, device=DEVICE)).cpu()


# --------------------------------------------------------------------------
# The Faddeeva function
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("x", "y", "expected"), FIFTY_DIGIT_VALUES)
def test_faddeeva_real_matches_fifty_digit_arithmetic(x, y, expected):
    """Relative, not absolute: the optical depth multiplies ``Re w`` by ~1e9."""
    assert float(_faddeeva(x, y)[0]) == pytest.approx(expected, rel=2e-13, abs=0)


def test_faddeeva_real_matches_scipy_for_every_lyman_line():
    """Dense in the core, across the switch, and out to the far damping wings."""
    x = np.concatenate(
        [
            np.linspace(-12.0, 12.0, 20_001),
            FADDEEVA_SWITCH + np.linspace(-1e-9, 1e-9, 21),
            np.logspace(1.0, 4.5, 2_001),
        ]
    )
    worst = 0.0
    for gamma in V.GAMMAS_CGS:
        y = float(gamma / (np.sqrt(2) * V.SIGMA_CGS))
        assert 0 < y <= FADDEEVA_MAX_Y
        expected = wofz(x + 1j * y).real
        worst = max(
            worst, float(np.max(np.abs(_faddeeva(x, y).numpy() / expected - 1)))
        )
    # Measured 6e-14 on Linux/x86-64. SciPy itself is good to ~3e-14 here.
    assert worst < 5e-13, f"largest relative difference from SciPy: {worst:.2e}"


def test_faddeeva_real_is_even_in_x_to_round_off():
    """Neither expansion takes ``|x|``; the symmetry is a property of the series."""
    x = np.array([0.5, 3.0, 7.9, 8.1, 500.0])
    np.testing.assert_allclose(
        _faddeeva(x, Y_LYMAN_ALPHA).numpy(),
        _faddeeva(-x, Y_LYMAN_ALPHA).numpy(),
        rtol=1e-13,
        atol=0,
    )


# --------------------------------------------------------------------------
# Registration and profile agreement
# --------------------------------------------------------------------------


def test_the_backend_registers_through_the_agreement_gate():
    backend = V.get_backend("torch")
    assert backend.name == "torch"
    assert "torch" in V.available_backends()
    record = dict(V.backend_provenance("torch"))
    assert record["faddeeva_source"] == "gp_dla_finder._torch_voigt.faddeeva_real"
    assert record["compiled"] is False
    assert record["max_absolute_difference_from_numpy"] <= V.BACKEND_AGREEMENT_ATOL
    assert record["max_absolute_difference_broadened"] <= V.BACKEND_AGREEMENT_ATOL
    assert record["max_relative_decrement_difference"] <= V.BACKEND_DECREMENT_RTOL


@pytest.mark.parametrize(("z_dla", "log_nhi"), GRID)
@pytest.mark.parametrize("broadening", [False, True])
def test_profiles_sit_far_inside_the_agreement_gate(z_dla, log_nhi, broadening):
    """Measured 2e-15; the gate is 1e-11.

    The margin matters. The velocity ``wavelength * multiplier - c`` amplifies
    one unit in the last place of the multiplier to ~1e-12 in the profile, which
    is what a device-side division by a Python scalar produced before the
    multipliers were formed on the host. This bound would catch its return.
    """
    arguments = (PROBE, 10.0**log_nhi, z_dla, 3, V.PRODUCTION_KERNEL, broadening)
    difference = np.abs(
        V.get_backend("torch").absorption(*arguments)
        - V.get_backend("numpy").absorption(*arguments)
    )
    assert difference.max() < 1e-13


# --------------------------------------------------------------------------
# Batched profiles and the configuration that selects them
# --------------------------------------------------------------------------


def _torch_config(**overrides):
    settings = {
        "likelihood_backend": "torch",
        "likelihood_device": DEVICE,
        "voigt_backend": "torch",
    }
    return Config.desi_y3_fast(**{**settings, **overrides})


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("absorbers", [1, 2, 4])
def test_batched_profiles_equal_the_host_composition(joint, absorbers):
    """One call builds what ``multi_absorber_transmission`` builds row by row.

    The batch is shaped like a resampled rung: the first absorber of every
    sample is distinct, the partners repeat a few strong ones. That exercises
    the gathering of distinct absorbers, and 70 samples need more than one
    kernel call on the CPU.
    """
    from gp_dla_finder import load_model
    from gp_dla_finder.gp.spectrum import prepare_spectrum
    from synthetic import make_spectrum

    config = _torch_config()
    prepared = prepare_spectrum(make_spectrum(), load_model(), config)
    rng = np.random.default_rng(5)
    redshifts = rng.uniform(2.05, 2.55, (absorbers, 70))
    nhis = 10.0 ** rng.uniform(17.2, 22.5, (absorbers, 70))
    partners = rng.integers(0, 5, (absorbers - 1, 70))
    redshifts[1:] = np.take_along_axis(redshifts[1:], partners, axis=1)
    nhis[1:] = np.take_along_axis(nhis[1:], partners, axis=1)

    actual = prepare_absorber_profiles(prepared, config, joint=joint)(redshifts, nhis)
    assert actual.dtype == torch.float64 and actual.device.type == DEVICE
    expected = np.stack(
        [
            V.multi_absorber_transmission(
                prepared.padded_wavelength,
                nhis[:, i],
                redshifts[:, i],
                config.num_lines,
                kernel=config.lsf_kernel,
                convolution="joint" if joint else "legacy",
            )[prepared.mask_in_window]
            for i in range(redshifts.shape[1])
        ]
    )
    np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=1e-13, rtol=0)


def test_the_configuration_refuses_what_the_backend_does_not_do():
    with pytest.raises(ValueError, match="requires likelihood_backend='torch'"):
        Config.desi_y3_fast(voigt_backend="torch")
    with pytest.raises(ValueError, match="does not implement include_lyman_limit"):
        _torch_config(include_lyman_limit=True)


def test_the_backend_name_enters_the_configuration_identity():
    """A catalogue records which forward-model implementation produced it."""
    host = _torch_config(voigt_backend="numpy")
    assert _torch_config().digest != host.digest
    assert _torch_config().normalized()["voigt_backend"] == "torch"


@pytest.mark.slow
def test_the_evidence_ladder_agrees_with_the_numpy_backend():
    """Through FILTER and M4: same decisions, evidences equal to round-off.

    Both runs use the torch likelihood, so the Voigt backend is the only
    difference between them.
    """
    from gp_dla_finder.finder import Finder
    from synthetic import CORPUS, build

    (case,) = (c for c in CORPUS if c.name == "two-separated-dlas")
    results = {}
    for backend in ("numpy", "torch"):
        config = _torch_config(
            voigt_backend=backend,
            filter_low_likelihood=True,
            experimental_multi_absorber=True,
            max_absorbers=4,
        )
        results[backend] = Finder(config).run(build(case), targetid=1)

    host, device = (results[name].ladder for name in ("numpy", "torch"))
    assert device.selected_model == host.selected_model
    np.testing.assert_allclose(
        device.log_evidences, host.log_evidences, atol=1e-9, rtol=0, equal_nan=True
    )
    assert [
        (c.model, c.grid_z_abs, c.grid_log_nhi)
        for c in results["torch"].absorber_candidates
    ] == [
        (c.model, c.grid_z_abs, c.grid_log_nhi)
        for c in results["numpy"].absorber_candidates
    ]
