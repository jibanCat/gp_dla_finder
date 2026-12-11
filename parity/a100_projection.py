"""Project catalogue node-hours from a confirmed whole-node Perlmutter replay."""

import argparse
import json
import math
from pathlib import Path


def project(directory, spectra, cpu_node_hours):
    grid = json.loads((directory / "grid.json").read_text())
    if not grid["passed"]:
        raise ValueError("a successful acceptance grid and confirmation are required")
    confirmation = grid["confirmation"]
    report = json.loads((directory / confirmation["report"]).read_text())
    validated = report["validated"]
    winner = grid["fastest_observed"]
    if not (
        report["passed"]
        and report["placement_passed"]
        and report["backend"] == "a100"
        and report["node_count"] == 1
        and report["allocation"] == "operator_declared_exclusive_slurm_node"
        and report["nersc_host"] == "perlmutter"
        and report["slurm_job"] == grid["slurm_job"]
        and report["workers_per_gpu"] == winner["workers_per_gpu"]
        and report["provenance"]["likelihood_batch_size"] == winner["batch_size"]
        and not report["diagnostics"]
        and validated == report["attempted"] == confirmation["validated_spectra"]
        and validated > 0
    ):
        raise ValueError(
            "confirmation requires validated spectra on one Perlmutter GPU node"
        )
    seconds = confirmation["invocation_seconds"]
    if (
        not math.isfinite(seconds)
        or not (seconds >= report["seconds"] > 0)
        or spectra <= 0
        or not (math.isfinite(cpu_node_hours) and cpu_node_hours > 0)
    ):
        raise ValueError(
            "duration, spectrum count and CPU reference node-hours must be positive"
        )
    # Include launcher startup and validation of all completed spectra.
    rate = validated * 3600 / seconds
    hours = spectra / rate
    return {
        "slurm_job": report["slurm_job"],
        "manifest_sha256": report["manifest_sha256"],
        "config_digest": report["config_digest"],
        "workers_per_gpu": report["workers_per_gpu"],
        "batch_size": winner["batch_size"],
        "confirmed_spectra": validated,
        "confirmation_invocation_seconds": seconds,
        "validated_spectra_per_gpu_node_hour": rate,
        "catalogue_spectra_assumed": spectra,
        "projected_gpu_node_hours_for_frozen_target_mix": hours,
        "historical_cpu_node_hours": cpu_node_hours,
        "gpu_rate_to_match_historical_node_hours": spectra / cpu_node_hours,
        "ratio_historical_cpu_to_projected_gpu_node_hours": cpu_node_hours / hours,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Completed A100 grid run directory"
    )
    parser.add_argument(
        "--spectra", required=True, type=int, help="Eligible input spectrum count"
    )
    parser.add_argument("--cpu-node-hours", required=True, type=float)
    args = parser.parse_args()
    print(
        json.dumps(project(args.directory, args.spectra, args.cpu_node_hours), indent=2)
    )


if __name__ == "__main__":
    main()
