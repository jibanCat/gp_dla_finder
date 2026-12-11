"""Offline accounting and trace-format regressions for the Slurm experiment."""

import csv
import json
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest
from parity import a100_grid
from parity.a100_diagnostics import summarize_gpu_samples, summarize_profile


def test_gpu_telemetry_uses_all_devices_in_the_benchmark_interval(tmp_path):
    path = tmp_path / "gpu.csv"
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(("unix", "uuid", "utilization_pct", "used_mib", "total_mib"))
        for device in range(4):
            for stamp, util in ((1.0, 99), (2.1, 20), (3.5, 60), (5.0, 99)):
                writer.writerow((stamp, device, util, util * 10, 40960))
    gpu = summarize_gpu_samples(path, 2, 4)
    assert len(gpu) == 4
    assert gpu["0"] == {
        "samples": 2,
        "mean_utilization_pct": 40,
        "peak_sampled_used_mib": 600,
        "total_mib": 40960,
    }
    with pytest.raises(ValueError, match="all four"):
        summarize_gpu_samples(path, 6, 9)


def test_nsight_worker_coverage_and_overlap(tmp_path):
    db_path = tmp_path / "trace.sqlite"
    with sqlite3.connect(db_path) as db:
        db.executescript("""
          CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid);
          CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
              globalPid, copyKind, bytes, start, end);
          CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(globalTid, nameId, start, end);
          CREATE TABLE StringIds(id, value);
          INSERT INTO StringIds VALUES (1,'cudaStreamSynchronize_v3020');
        """)
        # PID 100 is the orchestrating process. Only PID 101 ran the science.
        for pid in (100, 101):
            gp = (2 << 56) | (pid << 24)
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?)", (gp,))
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?)",
                [(gp, 1, 80, 10, 90), (gp, 2, 8, 100, 120)],
            )
            db.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, 1, 50, 170)",
                (gp | 12,),
            )
    worker = {"pid": 101, "finder_calls": 2, "voigt_calls": 800, "voigt_cpu_ns": 1000}
    path = tmp_path / "worker-101.json"
    path.write_text(json.dumps(worker))
    report = summarize_profile(tmp_path, db_path, validated=2)
    assert report["worker_totals"]["voigt_cpu_ns"] == 1000
    assert report["device_copies"] == [
        {"direction": "HtoD", "calls": 1, "bytes": 80, "gpu_ns": 80},
        {"direction": "DtoH", "calls": 1, "bytes": 8, "gpu_ns": 20},
    ]
    assert report["host_sync_and_copy_apis"][0]["host_ns"] == 120
    with pytest.raises(ValueError, match="every validated"):
        summarize_profile(tmp_path, db_path, validated=3)
    path.write_text(json.dumps({**worker, "pid": 102}))
    with pytest.raises(ValueError, match="every active"):
        summarize_profile(tmp_path, db_path, validated=2)


@pytest.mark.parametrize("fail", [None, "trial", "profile"])
def test_grid_ranking_and_independent_confirmation(tmp_path, monkeypatch, fail):
    out = tmp_path / "run"
    monkeypatch.setenv("NERSC_HOST", "perlmutter")
    monkeypatch.setenv("SLURM_JOB_ID", "local-test")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    mock_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            device_count=lambda: 4,
            get_device_name=lambda i: "A100 fixture",
            get_device_properties=lambda i: SimpleNamespace(uuid=str(i)),
        ),
        __version__="test",
        version=SimpleNamespace(cuda="test"),
    )
    monkeypatch.setitem(sys.modules, "torch", mock_torch)
    monkeypatch.setattr(a100_grid.shutil, "which", lambda name: name)
    monkeypatch.setattr(a100_grid, "driver_inventory", lambda: [])
    monkeypatch.setattr(a100_grid.subprocess, "check_output", lambda *a, **kw: "test")
    gates = []
    monkeypatch.setattr(a100_grid, "execute", lambda cmd, log, env: gates.append(cmd))
    runs = []

    def run_cell(root, name, layout, repeats, env, profile=False):
        runs.append((name, layout))
        if fail == "trial" and name == "trial-1-w2-b64":
            raise subprocess.CalledProcessError(1, ["mock benchmark"])
        if profile:
            if fail == "profile":
                raise ValueError("mock trace missing worker events")
            return name + "/profile.json"
        # Pool rates are 1800 and 3600. Hold the fastest out of the confirmation clock.
        seconds = (40 if layout[0] == 1 else 20) if name != "confirmation" else 30
        return {
            "validated_spectra": 20,
            "seconds": seconds,
            "validated_spectra_per_node_hour": 72000 / seconds,
            "report": name + "/benchmark.json",
        }

    monkeypatch.setattr(a100_grid, "run_cell", run_cell)
    args = ["--out", str(out), "--workers-per-gpu", "1", "2", "--batch-sizes", "64"]
    if fail == "trial":
        with pytest.raises(RuntimeError, match="grid incomplete"):
            a100_grid.main(args)
    elif fail == "profile":
        with pytest.raises(ValueError, match="missing worker events"):
            a100_grid.main(args)
    else:
        a100_grid.main(args)
    grid = json.loads((out / "grid.json").read_text())
    assert len(gates) == 2
    assert [p for _, p in runs[:4]] == [(1, 64), (2, 64), (2, 64), (1, 64)]
    if fail == "trial":
        assert not grid["passed"] and "confirmation" not in grid
        assert grid["failures"][0]["trial"] == "trial-1-w2-b64"
    elif fail == "profile":
        assert not grid["passed"] and grid["status"] == "awaiting_diagnostics"
        assert grid["confirmation"]["validated_spectra_per_node_hour"] == 2400
        assert grid["failures"][0]["diagnostic"] == "profile-w1-b64"
    else:
        assert grid["passed"]
        assert grid["fastest_observed"] == {"workers_per_gpu": 2, "batch_size": 64}
        assert grid["cells"][1]["trial_rate_range"] == [3600, 3600]
        assert grid["confirmation"]["validated_spectra_per_node_hour"] == 2400
        assert [name for name, _ in runs[4:]] == [
            "confirmation",
            "profile-w1-b64",
            "profile-w2-b64",
        ]
