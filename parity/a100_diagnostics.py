"""Worker and device measurements for the one-node A100 validation experiment."""

import csv
import json
import os
import resource
import sqlite3
import subprocess
from collections import defaultdict
from functools import wraps
from importlib import import_module
from statistics import mean
from time import perf_counter_ns, process_time_ns, time


def driver_inventory():
    fields = ("index", "uuid", "name", "pci.bus_id", "driver_version")
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader"],
        text=True,
    )
    return [
        dict(zip(fields, row, strict=True))
        for row in csv.reader(rows.splitlines(), skipinitialspace=True)
    ]


def install_worker_timers(out):
    """Install once inside a newly spawned diagnostic worker, after device binding."""
    import torch

    from gp_dla_finder.finder import Finder
    from gp_dla_finder.gp import evidence

    voigt = import_module("gp_dla_finder.voigt")
    totals = defaultdict(int)

    def timed(fn, label):
        @wraps(fn)
        def call(*args, **kwargs):
            cpu, wall = process_time_ns(), perf_counter_ns()
            result = fn(*args, **kwargs)
            totals[f"{label}_cpu_ns"] += process_time_ns() - cpu
            totals[f"{label}_wall_ns"] += perf_counter_ns() - wall
            totals[f"{label}_calls"] += 1
            return result

        return call

    # M1 binds the callable in gp.evidence. Multi-DLA imports it from voigt.
    voigt.voigt_absorption = evidence.voigt_absorption = timed(
        voigt.voigt_absorption, "voigt"
    )
    # The torch Voigt backend builds batches on the device instead of calling
    # voigt_absorption. Its builder carries the same label. On CUDA that is the
    # host time spent launching kernels; their device time is in the Nsight trace.
    torch_voigt = import_module("gp_dla_finder._torch_voigt")
    prepare = torch_voigt.prepare_absorber_profiles

    @wraps(prepare)
    def prepare_timed(*args, **kwargs):
        return timed(prepare(*args, **kwargs), "voigt")

    torch_voigt.prepare_absorber_profiles = prepare_timed
    run = timed(Finder.run, "finder")
    path = out / f"worker-{os.getpid()}.json"

    @wraps(Finder.run)
    def record(*args, **kwargs):
        result = run(*args, **kwargs)
        stats = {
            **totals,
            "pid": os.getpid(),
            "visible_gpu_index": torch.cuda.current_device(),
            "peak_cpu_rss_kib_linux": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        path.write_text(json.dumps(stats, indent=2) + "\n")
        return result

    Finder.run = record


def sample_gpus(stop, path):
    """Poll outside the science processes. Keep raw samples including launcher edges."""
    fields = "uuid,utilization.gpu,memory.used,memory.total"
    cmd = ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
    with path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["unix", "uuid", "utilization_pct", "used_mib", "total_mib"])
        while not stop.is_set():
            begin = time()
            rows = subprocess.check_output(cmd, text=True, timeout=15)
            midpoint = (begin + time()) / 2
            for row in csv.reader(rows.splitlines(), skipinitialspace=True):
                writer.writerow([midpoint, *row])
            stream.flush()
            stop.wait(1)


def summarize_gpu_samples(path, start, finish):
    devices = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if start <= float(row["unix"]) <= finish:
                devices[row["uuid"]].append(row)
    if len(devices) != 4:
        raise ValueError("in-window nvidia-smi samples required for all four devices")
    return {
        device: {
            "samples": len(rows),
            "mean_utilization_pct": mean(float(r["utilization_pct"]) for r in rows),
            "peak_sampled_used_mib": max(float(r["used_mib"]) for r in rows),
            "total_mib": float(rows[0]["total_mib"]),
        }
        for device, rows in devices.items()
    }


def summarize_profile(out, db_path, validated):
    """Sum per-worker activity. Device and host event durations can overlap."""
    workers = [json.loads(p.read_text()) for p in sorted(out.glob("worker-*.json"))]
    if sum(w["finder_calls"] for w in workers) != validated:
        raise ValueError("worker profiles do not cover every validated spectrum")
    if not workers or any(w["voigt_calls"] < 1 for w in workers):
        raise ValueError("incomplete Voigt instrumentation")
    # Nsight globalTid and globalPid encode the Linux PID in bits 24..47.
    pids = {w["pid"] for w in workers}
    with sqlite3.connect(db_path) as db:
        gpu_pids = {
            row[0]
            for row in db.execute(
                "SELECT DISTINCT ((globalPid >> 24) & 16777215) "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL"
            )
        }
        if not pids <= gpu_pids:
            raise ValueError("Nsight did not trace every active Finder worker")
        pid_args = ",".join("?" for _ in pids)
        copies = [
            {
                "direction": {1: "HtoD", 2: "DtoH"}.get(kind, str(kind)),
                "calls": n,
                "bytes": nbytes,
                "gpu_ns": duration,
            }
            for kind, n, nbytes, duration in db.execute(
                "SELECT copyKind, count(*), sum(bytes), sum(end-start) "
                "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE ((globalPid >> 24) & 16777215) "
                f"IN ({pid_args}) GROUP BY copyKind",
                tuple(pids),
            )
        ]
        if not {"HtoD", "DtoH"} <= {c["direction"] for c in copies}:
            raise ValueError("Nsight trace is missing host/device transfers")
        apis = [
            {"name": name, "calls": n, "host_ns": duration}
            for name, n, duration in db.execute(
                "SELECT s.value, count(*), sum(r.end-r.start) "
                "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId "
                f"WHERE ((r.globalTid >> 24) & 16777215) IN ({pid_args}) "
                "AND (s.value LIKE '%Synchronize%' OR s.value LIKE '%Memcpy%') "
                "GROUP BY s.value",
                tuple(pids),
            )
        ]
        if not apis:
            raise ValueError("Nsight trace is missing CUDA runtime API timing")
    return {
        "validated": validated,
        "worker_totals": {
            k: sum(w[k] for w in workers)
            for k in workers[0]
            if k.endswith(("_ns", "_calls"))
        },
        "workers": workers,
        "device_copies": copies,
        "host_sync_and_copy_apis": apis,
        "scope": (
            "Cumulative worker durations. Voigt is inside Finder. "
            "CUDA API times include waits. Host and device activities overlap."
        ),
    }
