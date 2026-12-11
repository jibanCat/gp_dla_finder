"""Node-local placement and acceptance accounting for the throughput runner."""

import json
import math

import numpy as np
import pytest
from parity import public_desi_benchmark as bench
from parity.a100_projection import project


def test_multiple_workers_keep_balanced_gpu_assignments():
    names = ["NVIDIA A100-SXM4-40GB"] * 4
    assert bench.gpu_slots(names, 8, None, True) == list(range(4)) * 2
    assert bench.gpu_slots(names, None, 4, True) == list(range(4)) * 4
    with pytest.raises(ValueError, match="multiple"):
        bench.gpu_slots(names, 5, None, True)
    with pytest.raises(ValueError, match="four visible"):
        bench.gpu_slots(names[:2], None, 2, True)
    with pytest.raises(ValueError, match="A100"):
        bench.gpu_slots(["other GPU"], 1, None, False)


@pytest.mark.parametrize("shift_tuple", [False, True])
def test_rate_requires_exact_grid_winner(monkeypatch, tmp_path, shift_tuple):
    manifest, config = bench.read_manifest()
    # This sightline has an M4 winner with an ordered four-element grid tuple.
    target = next(t for t in manifest["targets"] if t["targetid"] == 39627563030546926)
    monkeypatch.setattr(bench, "read_manifest", lambda: ({"targets": [target]}, config))
    gold = json.loads(
        (bench.FIXTURE / str(target["targetid"]) / "gold.json").read_text()
    )
    final = gold["final"]
    # Reconstruct the measured candidate values with the platform's scalar
    # log10, just as Finder does, before perturbing a coordinate by one ULP.
    finder = bench.Finder(config)
    redshifts = bench.grid_redshifts(finder, bench.read_spectrum(target))
    for candidate, index in zip(
        final["discrete"]["candidates"], gold["winning_tuple"], strict=True
    ):
        candidate[1:] = (
            redshifts[index],
            float(np.log10(finder.grid.nhi_samples[index])),
        )
    if shift_tuple:
        candidate = final["discrete"]["candidates"][0]
        candidate[1] = math.nextafter(candidate[1], math.inf)
    monkeypatch.setattr(
        bench, "run_target", lambda job: (target["targetid"], final, 1, None)
    )
    out = tmp_path / "bench"
    status = bench.main(["--backend", "scalar", "--workers", "1", "--out", str(out)])
    report = json.loads((out / "benchmark.json").read_text())
    assert report["completed"] == 1
    assert report["validated"] == int(not shift_tuple)
    if shift_tuple:
        assert status == 1 and report["validated_spectra_per_host_hour"] is None
        assert report["mismatches"][0]["issues"] == ["ordered winning grid tuple"]
    else:
        assert status == 0 and report["validated_spectra_per_host_hour"] > 0


def test_projection_uses_complete_confirmation_wall(tmp_path):
    winner = {"workers_per_gpu": 2, "batch_size": 128}
    grid = {
        "passed": True,
        "slurm_job": "test",
        "fastest_observed": winner,
        "confirmation": {
            "report": "confirmation.json",
            "validated_spectra": 8,
            "invocation_seconds": 36,
        },
    }
    (tmp_path / "grid.json").write_text(json.dumps(grid))
    report = {
        "passed": True,
        "placement_passed": True,
        "backend": "a100",
        "node_count": 1,
        "allocation": "operator_declared_exclusive_slurm_node",
        "nersc_host": "perlmutter",
        "slurm_job": "test",
        "diagnostics": False,
        "validated": 8,
        "attempted": 8,
        "seconds": 30,
        "workers_per_gpu": 2,
        "provenance": {"likelihood_batch_size": 128},
        "manifest_sha256": "fixture",
        "config_digest": "fixture",
    }
    path = tmp_path / "confirmation.json"
    path.write_text(json.dumps(report))
    estimate = project(tmp_path, 1600, 4)
    assert estimate["validated_spectra_per_gpu_node_hour"] == 800
    assert estimate["projected_gpu_node_hours_for_frozen_target_mix"] == 2
    path.write_text(json.dumps({**report, "validated": 7}))
    with pytest.raises(ValueError, match="validated spectra"):
        project(tmp_path, 1600, 4)
