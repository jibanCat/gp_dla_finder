"""Time complete Finder replays on one host, using the blind part of the DR1 fixture."""

import argparse
import json
import multiprocessing
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, time

from parity.likelihood_checks import (
    compare_final,
    final_science,
    grid_redshifts,
    ordered_grid_tuple,
)
from parity.public_desi import (
    FIXTURE,
    backend_config,
    read_manifest,
    read_spectrum,
    sha256,
    verify_file,
)

from gp_dla_finder.finder import Finder


def initialize_worker(config, out, devices, diagnostics=False):
    global _finder, _out, _device
    _device = None
    if config.likelihood_backend == "torch":
        import torch

        torch.set_num_threads(1)
        if config.likelihood_device == "cuda":
            _device = devices.get()
            torch.cuda.set_device(_device)
    if diagnostics:
        from parity.a100_diagnostics import install_worker_timers

        install_worker_timers(out)
    _finder = Finder(config)
    _out = out


def run_target(job):
    sequence, target = job
    tid = target["targetid"]
    fit = _finder.run(read_spectrum(target), targetid=tid)
    final = final_science(fit, target["sky"], _out / f"{sequence}-{tid}.fits")
    return tid, final, os.getpid(), _device


def gpu_slots(names, workers, per_gpu, whole_node):
    """Assign local CUDA ordinals equally to persistent spectrum workers."""
    if not names or any("A100" not in name for name in names):
        raise ValueError("the A100 benchmark requires visible NVIDIA A100 devices")
    if whole_node and len(names) != 4:
        raise ValueError("a whole Perlmutter GPU node requires four visible A100s")
    if per_gpu is None:
        per_gpu, remainder = divmod(workers, len(names))
        if remainder:
            raise ValueError(
                "total workers must be a multiple of the visible GPU count"
            )
    if per_gpu < 1:
        raise ValueError("use at least one spectrum worker per visible GPU")
    return list(range(len(names))) * per_gpu


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", required=True, choices=("scalar", "torch-cpu", "a100")
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--workers", type=int, help="Total persistent spectrum workers")
    group.add_argument(
        "--workers-per-gpu",
        type=int,
        help="Persistent spectrum workers on each visible A100",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--voigt-backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Collect separate A100 worker profiles",
    )
    parser.add_argument(
        "--whole-node",
        action="store_true",
        help="Attest to an exclusive Perlmutter node and report node-hours",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    manifest, cfg = read_manifest()
    targets = [t for t in manifest["targets"] if t["representative"]]
    jobs = list(enumerate(targets * args.repeats))
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", 1))
    if args.repeats < 1 or args.batch_size < 1 or nodes != 1:
        parser.error("use one node, positive repeats and a positive batch size")
    if args.whole_node and (
        not os.environ.get("SLURM_JOB_ID") or "SLURM_JOB_NUM_NODES" not in os.environ
    ):
        parser.error("--whole-node requires a single-node Slurm allocation")
    workers = args.workers
    slots = []
    gpu_names = []
    torch_version = cuda_version = None
    if args.backend != "scalar":
        import torch

        torch_version, cuda_version = str(torch.__version__), torch.version.cuda
    if args.backend == "a100":
        gpu_names = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
        try:
            slots = gpu_slots(gpu_names, workers, args.workers_per_gpu, args.whole_node)
        except ValueError as exc:
            parser.error(str(exc))
        workers = len(slots)
    elif args.workers_per_gpu is not None or args.diagnostics:
        parser.error("--workers-per-gpu and --diagnostics require the A100 backend")
    if not 1 <= workers <= len(jobs):
        parser.error("use at least one sightline per worker")
    if args.backend == "scalar" and args.voigt_backend != "numpy":
        parser.error("the scalar backend uses the NumPy Voigt backend")
    config = backend_config(cfg, args.backend, args.batch_size, args.voigt_backend)
    args.out.mkdir(parents=True, exist_ok=False)
    expected = {}
    for t in targets:
        path = FIXTURE / str(t["targetid"]) / "gold.json"
        verify_file(path, t["gold_sha256"]["gold.json"])
        expected[t["targetid"]] = json.loads(path.read_text())
    ctx = multiprocessing.get_context("spawn")
    devices = None
    if slots:
        devices = ctx.SimpleQueue()
        for device in slots:
            devices.put(device)
    initargs = (config, args.out, devices, args.diagnostics)
    started_unix = time()
    start = perf_counter()
    if workers == 1:
        initialize_worker(*initargs)
        actual = [run_target(job) for job in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=initialize_worker,
            initargs=initargs,
        ) as pool:
            actual = list(pool.map(run_target, jobs, chunksize=1))
    elapsed = perf_counter() - start
    finished_unix = time()
    if devices is not None:
        devices.close()

    # Check every timed FITS readback against the upstream catalogue, including
    # the exact ordered grid indices. Validation itself is outside the timer.
    reference = Finder(cfg)
    redshifts = {
        t["targetid"]: grid_redshifts(reference, read_spectrum(t)) for t in targets
    }
    mismatches = []
    placement = {}
    completed = validated = 0
    for (seq, target), (tid, final, pid, device) in zip(jobs, actual, strict=True):
        expected_id = target["targetid"]
        gold = expected[expected_id]
        issues = compare_final(gold["final"], final)
        if tid != expected_id:
            issues.append("unexpected targetid")
        discrete = final["discrete"]
        if (
            ordered_grid_tuple(
                discrete["candidates"], redshifts[expected_id], reference.grid
            )
            != gold["winning_tuple"]
        ):
            issues.append("ordered winning grid tuple")
        if issues:
            mismatches.append(
                {"sequence": seq, "targetid": expected_id, "issues": issues}
            )
        complete = discrete["status"] == "completed"
        completed += complete
        validated += complete and not issues
        placement.setdefault(pid, {"device": device, "spectra": 0})["spectra"] += 1
    placement_ok = not slots or sorted(
        w["device"] for w in placement.values()
    ) == sorted(slots)
    passed = validated == len(jobs) and placement_ok
    allocation = "operator_declared_exclusive_slurm_node" if args.whole_node else "host"
    result = {
        "manifest_sha256": sha256(FIXTURE / "manifest.json"),
        "allocation": allocation,
        "host": platform.platform(),
        "machine": platform.machine(),
        "backend": args.backend,
        "voigt_backend": args.voigt_backend,
        "provenance": config.likelihood_provenance,
        "node_count": nodes,
        "workers": workers,
        "workers_per_gpu": workers // len(gpu_names) if gpu_names else None,
        "gpu_devices": gpu_names,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "worker_placement": placement,
        "placement_passed": placement_ok,
        "diagnostics": args.diagnostics,
        "config_digest": config.digest,
        "logical_cpus": os.cpu_count(),
        "affinity_logical_cpus": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "slurm_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "nersc_host": os.environ.get("NERSC_HOST"),
        "hostname": platform.node(),
        "threads": {
            k: os.environ.get(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        "targetids": [t["targetid"] for t in targets],
        "repeats": args.repeats,
        "attempted": len(jobs),
        "completed": completed,
        "validated": validated,
        "started_unix": started_unix,
        "finished_unix": finished_unix,
        "seconds": elapsed,
        "passed": passed,
        "mismatches": mismatches,
    }
    rate = validated * 3600 / elapsed if passed and not args.diagnostics else None
    unit = "node_hour" if args.whole_node else "host_hour"
    result[f"completed_spectra_per_{unit}"] = rate
    result[f"validated_spectra_per_{unit}"] = rate
    (args.out / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
