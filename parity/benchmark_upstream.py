"""Measure the pinned DESI-GP's native sample workers on the blind DR1 targets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from parity.likelihood_checks import compare_final, spectrum_decision
from parity.public_desi import (
    FIXTURE,
    read_manifest,
    read_spectrum,
    sha256,
    verify_file,
)
from parity.public_desi_reference import prior_inputs, reference_output
from parity.test_desi_filter_catalogue import run_reference
from pytest import MonkeyPatch

from gp_dla_finder import load_model, load_sample_grid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--prior-dir",
        type=Path,
        required=True,
        help="Directory containing the two verified upstream prior files",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--all-targets",
        action="store_true",
        help="Also replay the threshold cases for spectrum-level parity",
    )
    args = parser.parse_args(argv)
    if min(args.workers, args.repeats) < 1:
        parser.error("workers and repeats must be positive")
    manifest, config = read_manifest()
    targets = [
        t for t in manifest["targets"] if args.all_targets or t["representative"]
    ]
    for source in manifest["upstream_prior_sources"]:
        verify_file(args.prior_dir / source["name"], source["sha256"])
    args.out.mkdir(parents=True, exist_ok=False)
    priors = prior_inputs(args.prior_dir, args.out)
    gold = {}
    for target in targets:
        tid = target["targetid"]
        file = FIXTURE / str(tid) / "gold.json"
        verify_file(file, target["gold_sha256"]["gold.json"])
        gold[tid] = json.loads(file.read_text())

    start = perf_counter()
    model = load_model(manifest["model"])
    grid = load_sample_grid(config.sample_grid)
    actual = []
    for sequence, target in enumerate(targets * args.repeats):
        tid = target["targetid"]
        directory = args.out / f"{sequence}-{tid}"
        directory.mkdir()
        with MonkeyPatch.context() as patches:
            result, rows = run_reference(
                directory,
                patches,
                read_spectrum(target),
                config,
                model,
                grid,
                targetid=tid,
                coordinates=target["sky"],
                prior_files=priors,
                workers=args.workers,
            )
        indices, final = reference_output(result, rows, tid, config, directory)
        actual.append((tid, indices, final))
    elapsed = perf_counter() - start
    mismatches = []
    for tid, indices, final in actual:
        issues = compare_final(gold[tid]["final"], final)
        if indices != gold[tid]["winning_tuple"]:
            issues.append("ordered winning grid tuple")
        if issues:
            mismatches.append((tid, issues))
    completed = len(actual)
    report = {
        "backend": "upstream",
        "reference": manifest["upstream_commit"],
        "manifest_sha256": sha256(FIXTURE / "manifest.json"),
        "workers": args.workers,
        "repeats": args.repeats,
        "targetids": [t["targetid"] for t in targets],
        "attempted": len(targets) * args.repeats,
        "completed": completed,
        "seconds": elapsed,
        "passed": not mismatches,
        "mismatches": mismatches,
        "completed_spectra_per_host_hour": None
        if mismatches
        else completed * 3600 / elapsed,
    }
    if args.all_targets:
        report["spectra"] = [
            {"targetid": tid, **spectrum_decision(final)} for tid, _, final in actual
        ]
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
