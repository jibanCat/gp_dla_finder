"""Check the raw DR1 replays and collect the numbers used in the review figures."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from parity.likelihood_checks import spectrum_decision
from parity.likelihood_tolerances import (
    CATALOGUE_ATOL,
    POSTERIOR_ATOL,
    POSTERIOR_RTOL,
    SELECTION_CUTS,
)
from parity.public_desi import FIXTURE, read_manifest, sha256, verify_file
from parity.reports.dr1_cpu.measure import MODES, REPEATS, WORKERS


def read(path):
    return json.loads(path.read_text())


def collect(run, host_label=None):
    manifest, _ = read_manifest()
    digest = sha256(FIXTURE / "manifest.json")
    protocol = read(run / "protocol.json")
    blind_ids = [t["targetid"] for t in manifest["targets"] if t["representative"]]
    target_ids = [t["targetid"] for t in manifest["targets"]]

    def checked(name, filename):
        result = read(run / name / filename)
        if not result["passed"] or result["manifest_sha256"] != digest:
            raise ValueError(f"{name} failed parity or used a different manifest")
        return result

    upstream = checked("parity-upstream", "benchmark.json")
    if upstream["reference"] != manifest["upstream_commit"] or upstream[
        "completed"
    ] != len(target_ids):
        raise ValueError("incomplete upstream reference replay")
    runs = {"upstream": upstream["spectra"]}
    stages = {}
    backends = {}
    for mode in MODES[1:]:
        report = checked(f"parity-{mode}", "report.json")
        if (
            report["detection_thresholds"] != list(SELECTION_CUTS)
            or report["backend"] != mode
        ):
            raise ValueError(f"unexpected detection policy or backend in {mode}")
        runs[mode] = report["targets"]
        backends[mode] = {k: report[k] for k in ("config_digest", "provenance")}
        stage_run = checked(f"stages-{mode}", "benchmark.json")
        if (
            stage_run["backend"] != mode
            or stage_run["provenance"] != report["provenance"]
            or stage_run["workers"] != 1
            or stage_run["completed"] != len(blind_ids)
            or stage_run["targetids"] != blind_ids
        ):
            raise ValueError(f"incomplete single-worker stage profile in {mode}")
        stages[mode] = read(run / f"stages-{mode}" / "stages.json")
    if any([r["targetid"] for r in rows] != target_ids for rows in runs.values()):
        raise ValueError(
            "spectrum-level records do not cover the frozen targets in order"
        )

    spectra = {}
    for i, target in enumerate(manifest["targets"]):
        tid = target["targetid"]
        file = FIXTURE / str(tid) / "gold.json"
        verify_file(file, target["gold_sha256"]["gold.json"])
        expected = spectrum_decision(read(file)["final"])
        per_mode = {}
        for mode, rows in runs.items():
            row = rows[i]
            if mode == "upstream":
                decision = {key: row[key] for key in expected}
            else:
                if not row["passed"]:
                    raise ValueError(f"{mode} failed for {tid}")
                decision = row["end_to_end"]["spectrum"]
            threshold_result = [decision["p_absorber"] >= cut for cut in SELECTION_CUTS]
            if (
                threshold_result != decision["detections"]
                or decision["detections"] != expected["detections"]
                or decision["selected_model"] != expected["selected_model"]
            ):
                raise ValueError(
                    f"{mode} returned a different detection or model for {tid}"
                )
            np.testing.assert_allclose(
                decision["p_absorber"],
                expected["p_absorber"],
                atol=POSTERIOR_ATOL,
                rtol=POSTERIOR_RTOL,
            )
            np.testing.assert_allclose(
                decision["catalogue_z_dla"],
                expected["catalogue_z_dla"],
                atol=CATALOGUE_ATOL,
                rtol=0,
            )
            per_mode[mode] = {"decision": decision}
            if mode != "upstream":
                per_mode[mode].update(
                    fixed_work=row["fixed_work"],
                    end_to_end_max_abs_delta=row["end_to_end"]["max_abs_delta"],
                    first_resampling_divergence=row["end_to_end"][
                        "first_resampling_divergence"
                    ],
                )
        spectra[str(tid)] = per_mode

    timings = []
    order = [tuple(point) for point in protocol["order"]]
    expected_points = {(t, m, w) for t in (1, 2) for m in MODES for w in WORKERS}
    if set(order) != expected_points or len(order) != len(expected_points):
        raise ValueError("the sweep requires two trials at each worker count and mode")
    for trial, mode, workers in order:
        row = checked(f"trial-{trial}-{mode}-{workers}", "benchmark.json")
        if (
            row["backend"] != mode
            or row["workers"] != workers
            or row["targetids"] != blind_ids
            or row["repeats"] != REPEATS
            or row["completed"] != row["attempted"]
            or row["completed"] != len(blind_ids) * REPEATS
        ):
            raise ValueError("inconsistent scaling workload")
        if mode == "upstream":
            if row["reference"] != upstream["reference"]:
                raise ValueError("different upstream revision in the scaling run")
        elif (
            row["allocation"] != "host"
            or row["threads"] != protocol["threads"]
            or row["provenance"] != backends[mode]["provenance"]
        ):
            raise ValueError(f"inconsistent backend or threading in {mode} timing")
        rate = row["completed"] * 3600 / row["seconds"]
        np.testing.assert_allclose(
            rate, row["completed_spectra_per_host_hour"], rtol=1e-12
        )
        timings.append(
            {
                "trial": trial,
                "mode": mode,
                "workers": workers,
                "completed": row["completed"],
                "seconds": row["seconds"],
            }
        )
    return {
        "manifest_sha256": digest,
        "host_label": host_label or protocol["system"],
        "reference": upstream["reference"],
        "protocol": protocol,
        "backends": backends,
        "detection_thresholds": list(SELECTION_CUTS),
        "timing_targetids": [str(tid) for tid in blind_ids],
        "spectra": spectra,
        "stages": stages,
        "timings": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--function-profile", type=Path)
    parser.add_argument("--host-label", help="Measured CPU model for the figures")
    args = parser.parse_args()
    measured = collect(args.run, args.host_label)
    args.out.write_text(json.dumps(measured, indent=2, allow_nan=False) + "\n")
    if args.function_profile:
        sections = []
        for mode in MODES:
            root = args.run / f"functions-{mode}"
            result = read(root / "replay/benchmark.json")
            if (
                not result["passed"]
                or result["backend"] != mode
                or result["manifest_sha256"] != measured["manifest_sha256"]
                or result["workers"] != 1
                or result["repeats"] != 1
                or list(map(str, result["targetids"])) != measured["timing_targetids"]
            ):
                raise ValueError(f"inconsistent {mode} function profile")
            sections.append((root / "functions.txt").read_text())
        args.function_profile.write_bytes(
            gzip.compress("\n".join(sections).encode(), mtime=0)
        )
