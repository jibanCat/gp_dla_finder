"""Run the gated four-A100 experiment from an exclusive one-node Slurm allocation."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from threading import Event
from time import perf_counter

from parity.a100_diagnostics import (
    driver_inventory,
    sample_gpus,
    summarize_gpu_samples,
    summarize_profile,
)


def execute(cmd, log, env):
    print(" ".join(map(str, cmd)), flush=True)
    with log.open("w") as stream:
        subprocess.run(
            cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, env=env
        )


def voigt_option(voigt):
    """Extra arguments for a non-default Voigt backend.

    The default adds nothing, so a default run issues exactly the commands of
    the protocol frozen before the option existed.
    """
    return [] if voigt == "numpy" else ["--voigt-backend", voigt]


def run_cell(root, name, layout, repeats, env, *, voigt="numpy", profile=False):
    workers, batch = layout
    out = root / name
    cmd = [
        sys.executable,
        "-m",
        "parity.public_desi_benchmark",
        "--whole-node",
        "--backend",
        "a100",
        "--workers-per-gpu",
        str(workers),
        "--batch-size",
        str(batch),
        "--repeats",
        str(repeats),
        "--out",
        str(out),
        *voigt_option(voigt),
    ]
    if profile:
        trace = root / f"{name}-cuda"
        execute(
            [
                "nsys",
                "profile",
                "--trace=cuda",
                "--sample=none",
                "--cpuctxsw=none",
                "--output",
                str(trace),
                *cmd,
                "--diagnostics",
            ],
            root / f"{name}.log",
            env,
        )
    else:
        # nvidia-smi runs in the parent. Bound samples to the benchmark's own clock.
        stop = Event()
        samples = root / f"{name}-gpu.csv"
        with ThreadPoolExecutor(max_workers=1) as pool:
            poll = pool.submit(sample_gpus, stop, samples)
            try:
                start = perf_counter()
                execute(cmd, root / f"{name}.log", env)
                invocation_seconds = perf_counter() - start
            finally:
                stop.set()
                poll.result()
    data = json.loads((out / "benchmark.json").read_text())
    if not data["passed"] or data["validated"] != data["attempted"]:
        raise RuntimeError(
            f"unvalidated spectra in {name}; see {out / 'benchmark.json'}"
        )
    if profile:
        db_path = trace.with_suffix(".sqlite")
        execute(
            [
                "nsys",
                "export",
                "--type=sqlite",
                "--output",
                str(db_path),
                str(trace.with_suffix(".nsys-rep")),
            ],
            root / f"{name}-export.log",
            env,
        )
        report = summarize_profile(out, db_path, data["validated"])
        (out / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
        return str(Path(name) / "profile.json")

    return {
        "report": str(Path(name) / "benchmark.json"),
        "workers_per_gpu": workers,
        "batch_size": batch,
        "validated_spectra": data["validated"],
        "seconds": data["seconds"],
        "invocation_seconds": invocation_seconds,
        "validated_spectra_per_invocation_hour": data["validated"]
        * 3600
        / invocation_seconds,
        "validated_spectra_per_node_hour": data["validated_spectra_per_node_hour"],
        "gpu": summarize_gpu_samples(
            samples, data["started_unix"], data["finished_unix"]
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers-per-gpu", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument(
        "--repeats",
        type=int,
        default=32,
        help="Repetitions of eight blind targets per point",
    )
    parser.add_argument("--diagnostic-repeats", type=int, default=4)
    parser.add_argument(
        "--voigt-backend",
        choices=("numpy", "torch"),
        default="numpy",
        help="Where absorber profiles are built: host NumPy or the A100 (torch)",
    )
    args = parser.parse_args(argv)
    if (
        os.environ.get("NERSC_HOST") != "perlmutter"
        or not os.environ.get("SLURM_JOB_ID")
        or os.environ.get("SLURM_JOB_NUM_NODES") != "1"
    ):
        parser.error("run inside one exclusively allocated Perlmutter GPU node")
    for label, values in (
        ("workers per GPU", args.workers_per_gpu),
        ("batch sizes", args.batch_sizes),
    ):
        if min(values) < 1 or len(set(values)) != len(values):
            parser.error(f"{label} must be positive and unique")
    if min(args.repeats, args.diagnostic_repeats) * 8 < max(args.workers_per_gpu) * 4:
        parser.error("each replay needs at least one target per worker")
    for tool in ("nsys", "nvidia-smi"):
        if not shutil.which(tool):
            parser.error(f"missing {tool} on PATH")
    import torch

    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 4 or any("A100" not in name for name in devices):
        parser.error("four visible NVIDIA A100s are required")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    progress = {
        "passed": False,
        "status": "incomplete",
        "slurm_job": os.environ["SLURM_JOB_ID"],
        "devices": devices,
        "nvidia_smi_devices": driver_inventory(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_uuids": [
            str(getattr(torch.cuda.get_device_properties(i), "uuid", "unavailable"))
            for i in range(len(devices))
        ],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "voigt_backend": args.voigt_backend,
        "nsys": subprocess.check_output(["nsys", "--version"], text=True).strip(),
    }
    grid_path = out / "grid.json"

    def checkpoint():
        temp = grid_path.with_suffix(".tmp")
        temp.write_text(json.dumps(progress, indent=2, allow_nan=False) + "\n")
        temp.replace(grid_path)

    checkpoint()
    env = {
        **os.environ,
        "GPDLA_TEST_DEVICE": "cuda",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
    }
    execute(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(Path(__file__).resolve().with_name("test_likelihood_samples.py")),
            "-o",
            "junit_family=legacy",
            "--junitxml",
            str(out / "samples.xml"),
        ],
        out / "samples.log",
        env,
    )
    for batch in args.batch_sizes:
        name = f"parity-b{batch}"
        execute(
            [
                sys.executable,
                "-m",
                "parity.public_desi",
                "check",
                "--backend",
                "a100",
                "--batch-size",
                str(batch),
                "--out",
                str(out / name),
                *voigt_option(args.voigt_backend),
            ],
            out / f"{name}.log",
            env,
        )

    # Forwarded to run_cell only when it is not the default; see voigt_option.
    voigt = {} if args.voigt_backend == "numpy" else {"voigt": args.voigt_backend}
    layouts = list(product(args.workers_per_gpu, args.batch_sizes))
    cells = {
        (w, b): {"workers_per_gpu": w, "batch_size": b, "trials": []}
        for w, b in layouts
    }
    progress["cells"] = list(cells.values())
    failures = []
    progress["failures"] = failures
    for trial, order in enumerate((layouts, layouts[::-1]), start=1):
        for layout in order:
            workers, batch = layout
            name = f"trial-{trial}-w{workers}-b{batch}"
            try:
                cells[layout]["trials"].append(
                    run_cell(out, name, layout, args.repeats, env, **voigt)
                )
            except (subprocess.SubprocessError, ValueError, RuntimeError) as exc:
                failures.append({"trial": name, "error": str(exc)})
            checkpoint()
    if failures:
        raise RuntimeError(f"grid incomplete; see {grid_path} and per-trial logs")

    for cell in cells.values():
        results = cell["trials"]
        count = sum(r["validated_spectra"] for r in results)
        seconds = sum(r["seconds"] for r in results)
        rates = [r["validated_spectra_per_node_hour"] for r in results]
        cell.update(
            {
                "validated_spectra": count,
                "seconds": seconds,
                "validated_spectra_per_node_hour": count * 3600 / seconds,
                "trial_rate_range": [min(rates), max(rates)],
            }
        )
    winner = max(
        cells.values(), key=lambda cell: cell["validated_spectra_per_node_hour"]
    )
    best = winner["workers_per_gpu"], winner["batch_size"]
    progress["fastest_observed"] = {"workers_per_gpu": best[0], "batch_size": best[1]}
    checkpoint()
    progress["confirmation"] = run_cell(
        out, "confirmation", best, args.repeats, env, **voigt
    )
    checkpoint()
    baseline = (
        min(args.workers_per_gpu),
        (128 if 128 in args.batch_sizes else args.batch_sizes[0]),
    )
    diagnostics = []
    progress["status"] = "awaiting_diagnostics"
    progress["diagnostics"] = diagnostics
    checkpoint()
    for layout in dict.fromkeys([baseline, best]):
        workers, batch = layout
        name = f"profile-w{workers}-b{batch}"
        try:
            path = run_cell(
                out, name, layout, args.diagnostic_repeats, env, profile=True, **voigt
            )
        except Exception as exc:
            failures.append({"diagnostic": name, "error": str(exc)})
            checkpoint()
            raise
        diagnostics.append(
            {"workers_per_gpu": workers, "batch_size": batch, "report": path}
        )
        checkpoint()
    progress.update(passed=True, status="complete")
    checkpoint()


if __name__ == "__main__":
    main()
