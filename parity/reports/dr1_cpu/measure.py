"""Run the public DR1 CPU review workload sequentially on one host."""

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

MODES = ("upstream", "scalar", "torch-cpu")
WORKERS = (1, 2, 4, 8)
REPEATS = 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    threads = dict.fromkeys(
        (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ),
        "1",
    )
    env = {**os.environ, **threads, "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0"}
    # Interleave the three modes and reverse the entire order on the second trial.
    first = [
        (mode, WORKERS[(i + offset) % len(WORKERS)])
        for i in range(len(WORKERS))
        for mode, offset in zip(MODES, (0, 2, 1), strict=True)
    ]
    order = [
        (trial, mode, workers)
        for trial, blocks in enumerate((first, list(reversed(first))), start=1)
        for mode, workers in blocks
    ]
    metadata = {
        "system": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "finder_source_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD:src/gp_dla_finder"], text=True
        ).strip(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "torch", "astropy")},
        "threads": threads,
        "order": order,
        "repeats_per_trial": REPEATS,
    }
    (args.out / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def run(name, module, *flags):
        cmd = [sys.executable, "-m", module, *flags, "--out", str(args.out / name)]
        with (args.out / f"{name}.log").open("w") as log:
            subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        print(name, flush=True)

    run(
        "parity-upstream",
        "parity.benchmark_upstream",
        "--all-targets",
        "--workers",
        "2",
        "--prior-dir",
        str(args.prior_dir),
    )
    for mode in ("scalar", "torch-cpu"):
        run(f"parity-{mode}", "parity.public_desi", "check", "--backend", mode)
        run(f"stages-{mode}", "parity.profile_desi_stages", "--backend", mode)
    for trial, mode, workers in order:
        name = f"trial-{trial}-{mode}-{workers}"
        flags = ("--workers", str(workers), "--repeats", str(REPEATS))
        if mode == "upstream":
            run(
                name,
                "parity.benchmark_upstream",
                *flags,
                "--prior-dir",
                str(args.prior_dir),
            )
        else:
            run(name, "parity.public_desi_benchmark", *flags, "--backend", mode)
    for mode in MODES:
        run(
            f"functions-{mode}",
            "parity.reports.dr1_cpu.functions",
            "--backend",
            mode,
            "--prior-dir",
            str(args.prior_dir),
        )


if __name__ == "__main__":
    main()
