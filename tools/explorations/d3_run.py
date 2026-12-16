"""Run the frozen twelve D3 integrations in a fresh directory."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import traceback
from pathlib import Path
from time import perf_counter, process_time

import d3
import numpy as np
import scipy
from d3_pilots import FLUX_SHA256, ORIGINAL_DRAWS_SHA256, digest, make_score, pilot

THREADS = (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def manifest():
    threads = {k: os.getenv(k) for k in THREADS}
    if set(threads.values()) != {"1"}:
        raise ValueError("Run serially with the four thread limits in D3.md")
    here = Path(__file__).resolve().parent
    rev = subprocess.check_output(
        ["git", "-C", str(here), "rev-parse", "HEAD"], text=True
    ).strip()
    scripts = [
        "D3-protocol.md",
        "paired_fit.py",
        "paired_model.py",
        "d3.py",
        "d3_pilots.py",
        "d3_run.py",
    ]
    sources = {k: hashlib.sha256((here / k).read_bytes()).hexdigest() for k in scripts}
    return dict(
        case="M2-0001-S20",
        revision=rev,
        sources=sources,
        flux_sha256=FLUX_SHA256,
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        threads=threads,
    )


def proposal(root, score, index, metadata):
    start = perf_counter()
    cpu = process_time()
    draws, info = pilot(score, index)
    metadata.update(info)
    bounds = score.bounds
    try:
        if index == 0 and info["draws_sha256"] != ORIGINAL_DRAWS_SHA256:
            raise ValueError("Original pilot draws differ from the archived baseline")
        means, scales = d3.freeze(draws, bounds)
    except Exception:
        np.savez(root / f"p{index}.npz", draws=draws, bounds=bounds)
        raise
    metadata.update(
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        bounds=bounds.tolist(),
        min_gap=score.gap,
        lower_per_chain=(draws[:, :, 2] <= d3.SPLIT).sum(axis=1).tolist(),
        means=means.tolist(),
        scales=scales.tolist(),
    )
    np.savez(
        root / f"p{index}.npz",
        draws=draws,
        bounds=bounds,
        means=means,
        scales=scales,
    )
    return means, scales


def integrate(path, score, reference, params, row):
    """Write raw arrays even when a score or downstream control fails."""
    n = row["n"]
    means, scales = params
    calls = score.calls
    start = perf_counter()
    cpu = process_time()
    u, labels = d3.sample(means, scales, row["seed"], n)
    logpost = np.full(n, -np.inf)
    logq = np.full(n, np.nan)
    try:
        logq = d3.log_density(u, means, scales)
        theta = score.bounds[:, 0] + u * np.ptp(score.bounds, axis=1)
        for j in np.flatnonzero(d3.inside_cube(u)):
            logpost[j] = score(theta[j])
        row.update(d3.summarize(theta, logpost, logq))
        row.update(
            failures=d3.failures(row),
            label_counts=np.bincount(labels, minlength=3).tolist(),
            outside_cube=int((~d3.inside_cube(u)).sum()),
            invalid=int(np.isneginf(logpost).sum()),
            unit_sha256=digest(u),
        )
    finally:
        row.update(
            calls=score.calls - calls,
            wall_s=perf_counter() - start,
            cpu_s=process_time() - cpu,
        )
        np.savez(path, u=u, labels=labels, logq=logq, logpost=logpost)
    start = perf_counter()
    row.update(
        d3.controls(
            reference, theta, logpost, logq, d3.control_log_density(u, means, scales)
        )
    )
    row["audit_s"] = perf_counter() - start
    if (
        row["max_logq_error"] > 1e-8
        or row["max_score_error"] > 1e-7
        or row["calls"] + row["invalid"] != n
    ):
        raise ArithmeticError("Numerical control failed")
    row["valid"] = True


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    result = dict(
        **manifest(), decision="INCONCLUSIVE", pilots=[], batches=[], complete=False
    )
    summary = root / "summary.json"
    save(summary, result)
    proposals = {}
    scorers = {}
    for p in range(2):
        info = {"index": p, "valid": False}
        result["pilots"].append(info)
        try:
            init = perf_counter()
            scorers[p] = make_score()
            info["init_s"] = perf_counter() - init
            proposals[p] = proposal(root, scorers[p], p, info)
            info["valid"] = True
        except Exception:
            info["error"] = traceback.format_exc()
        save(summary, result)
        print(
            "pilot", p, info.get("lower_per_chain"), info.get("error", ""), flush=True
        )

    # Both sets of moments are frozen before either receives new draws.
    try:
        init = perf_counter()
        reference = make_score(reference=True)
        result["control_init_s"] = perf_counter() - init
    except Exception:
        result["error"] = traceback.format_exc()
        save(summary, result)
        raise
    for p, n, r in d3.JOBS:
        key = f"p{p}-{n}-{r}"
        row = dict(index=p, n=n, repeat=r, seed=[20261216, 51, p, n, r], valid=False)
        if p not in proposals:
            row["error"] = "Unavailable pilot"
        else:
            try:
                integrate(root / f"{key}.npz", scorers[p], reference, proposals[p], row)
            except Exception:
                row["error"] = traceback.format_exc()
        result["batches"].append(row)
        save(summary, result)
        print(key, row.get("probability"), row.get("error", ""), flush=True)

    result.update(d3.assess(result["batches"]))
    result.update(complete=True, total_wall_s=perf_counter() - start)
    save(summary, result)
    print(result["decision"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    run(ap.parse_args().output)
