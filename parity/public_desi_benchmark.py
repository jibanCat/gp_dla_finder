"""Time complete Finder replays on one host, using the blind part of the DR1 fixture."""

import argparse
import json
import multiprocessing
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from parity.likelihood_checks import compare_final, final_science
from parity.public_desi import (
    FIXTURE,
    backend_config,
    read_manifest,
    read_spectrum,
    sha256,
    verify_file,
)

from gp_dla_finder.finder import Finder


def initialize_worker(config, out, devices):
    global _finder, _out
    if config.likelihood_backend == "torch":
        import torch

        torch.set_num_threads(1)
        if config.likelihood_device == "cuda":
            torch.cuda.set_device(devices.get() if devices is not None else 0)
    _finder = Finder(config)
    _out = out


def run_target(job):
    sequence, target = job
    tid = target["targetid"]
    fit = _finder.run(read_spectrum(target), targetid=tid)
    return tid, final_science(fit, target["sky"], _out / f"{sequence}-{tid}.fits")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", required=True, choices=("scalar", "torch-cpu", "a100")
    )
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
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
    if nodes != 1 or not 1 <= args.workers <= len(jobs):
        parser.error("use one node and at least one sightline per worker")
    if args.whole_node and (
        not os.environ.get("SLURM_JOB_ID") or "SLURM_JOB_NUM_NODES" not in os.environ
    ):
        parser.error("--whole-node requires a single-node Slurm allocation")
    if args.backend == "a100":
        import torch

        if args.whole_node and args.workers != 4:
            parser.error("the Perlmutter GPU node benchmark requires four A100 workers")
        if args.workers != torch.cuda.device_count() or any(
            "A100" not in torch.cuda.get_device_name(i) for i in range(args.workers)
        ):
            parser.error("use one worker per visible A100 on a single node")
    config = backend_config(cfg, args.backend, args.batch_size)
    args.out.mkdir(parents=True, exist_ok=False)
    expected = {}
    for t in targets:
        path = FIXTURE / str(t["targetid"]) / "gold.json"
        verify_file(path, t["gold_sha256"]["gold.json"])
        expected[t["targetid"]] = json.loads(path.read_text())["final"]
    ctx = multiprocessing.get_context("spawn")
    devices = None
    if args.backend == "a100" and args.workers > 1:
        devices = ctx.Queue()
        for device in range(args.workers):
            devices.put(device)
    initargs = (config, args.out, devices)
    start = perf_counter()
    if args.workers == 1:
        initialize_worker(*initargs)
        actual = [run_target(job) for job in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=initialize_worker,
            initargs=initargs,
        ) as pool:
            actual = list(pool.map(run_target, jobs, chunksize=1))
    elapsed = perf_counter() - start
    mismatches = [
        (tid, problems)
        for tid, final in actual
        if (problems := compare_final(expected[tid], final))
    ]
    completed = sum(f["discrete"]["status"] == "completed" for _, f in actual)
    passed = not mismatches and completed == len(jobs)
    allocation = "operator_declared_exclusive_slurm_node" if args.whole_node else "host"
    result = {
        "manifest_sha256": sha256(FIXTURE / "manifest.json"),
        "allocation": allocation,
        "host": platform.platform(),
        "machine": platform.machine(),
        "backend": args.backend,
        "provenance": config.likelihood_provenance,
        "node_count": nodes,
        "workers": args.workers,
        "logical_cpus": os.cpu_count(),
        "slurm_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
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
        "seconds": elapsed,
        "passed": passed,
        "mismatches": mismatches,
    }
    rate = completed * 3600 / elapsed if passed else None
    result[
        "completed_spectra_per_" + ("node_hour" if args.whole_node else "host_hour")
    ] = rate
    (args.out / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
