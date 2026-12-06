"""Scalar config identity predates the optional accelerator (PR #3, f700ec1)."""

import subprocess
import sys

import pytest

from gp_dla_finder import Config
from gp_dla_finder.catalogue import RUN_SCHEMA


@pytest.mark.parametrize(
    ("cfg", "digest"),
    [
        (Config.desi_y3(), "91e5d45af0fa69a7"),
        (Config.desi_y3(max_absorbers=1), "467b9347155d44eb"),
        (Config.desi_y3_fast(), "090ba82353479674"),
        (
            Config.desi_y3(
                filter_low_likelihood=True, experimental_multi_absorber=True
            ),
            "3d321e4f798c7809",
        ),
        (
            Config.desi_y3(
                max_absorbers=2, experimental_multi_absorber=True, compatibility="clean"
            ),
            "c99bed7c7db6cc5e",
        ),
    ],
)
def test_historical_scalar_digest(cfg, digest):
    assert cfg.digest == digest
    inactive = cfg.replace(likelihood_device="cuda", likelihood_batch_size=7)
    assert inactive.digest == digest
    assert inactive.preset == cfg.preset
    assert inactive.likelihood_provenance == {}


def test_only_torch_adds_settings_to_the_digest():
    scalar = Config.desi_y3()
    assert Config.desi_y3(likelihood_device="cuda").preset == scalar.preset
    cpu = scalar.replace(likelihood_backend="torch")
    assert cpu.likelihood_provenance == {
        "likelihood_backend": "torch",
        "likelihood_device": "cpu",
        "likelihood_dtype": "float64",
        "likelihood_batch_size": 128,
    }
    assert (
        len(
            {
                scalar.digest,
                cpu.digest,
                cpu.replace(likelihood_device="cuda").digest,
                cpu.replace(likelihood_batch_size=1).digest,
            }
        )
        == 4
    )
    assert cpu.replace(likelihood_backend="scalar").digest == scalar.digest


def test_likelihood_fields_follow_the_historical_run_schema():
    names = [column.name for column in RUN_SCHEMA]
    assert names[0] == "GPDLF_SCHEMA_VERSION"
    first_new = names.index("GPDLF_RNG_ALGORITHM") + 1
    assert names[first_new : first_new + 4] == [
        "GPDLF_LIKELIHOOD_BACKEND",
        "GPDLF_LIKELIHOOD_DEVICE",
        "GPDLF_LIKELIHOOD_DTYPE",
        "GPDLF_LIKELIHOOD_BATCH_SIZE",
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"likelihood_backend": "mistyped"},
        {"likelihood_device": "mps"},
        {"likelihood_batch_size": 0},
        {"likelihood_batch_size": True},
        {"likelihood_batch_size": 1.5},
    ],
)
def test_invalid_settings(changes):
    with pytest.raises(ValueError, match="likelihood_"):
        Config.desi_y3(**changes)


def test_default_import_and_finder_work_without_torch():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch'] = None\n"
            "from gp_dla_finder.finder import Finder\n"
            "assert Finder().config.likelihood_backend == 'scalar'\n"
            "assert 'gp_dla_finder.gp._torch_likelihood' not in sys.modules",
        ],
        check=True,
    )
