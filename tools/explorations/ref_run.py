"""One-shot reference stage. Run from the root of the registered PR checkout."""

import json
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
from hashlib import sha256
from pathlib import Path

import numpy as np
import paired_fit
import paired_model
import ref_inputs
import scipy
from ref_gate import GEOMETRY_LIMIT, decide
from ref_mesh import mesh, slabs, validate_mesh
from ref_tree import Region, readout, refine

HERE = Path(__file__).resolve().parent
MANIFEST = "7759e318d24dd58bb20eca5c9dcb3bd464a1b6706e024eb7ba9fd52b2cf0cfee"
THREADS = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
)


def alarm(*_):
    raise TimeoutError("Computation time cap reached")


def persist(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_layout(score, package, number, focal, output, state, record):
    cap = 2400000 if focal else (1200000 if len(score.bounds) == 4 else 125000)
    initial = mesh(score.bounds, score.gap, number, focal)
    error = validate_mesh(initial, score.bounds, score.gap, number)
    if not 0 <= error <= GEOMETRY_LIMIT:
        raise ArithmeticError(f"Geometry mismatch {error}")
    regions = [
        Region(score.bounds, score.gap, number, cap // len(initial), score)
        for _ in initial
    ]
    for cells, region in zip(initial, regions, strict=True):
        cost = region.n * sum(len(slabs(a, b, score.gap, number)) for a, b in cells)
        if cost > region.cap // 4:
            raise ArithmeticError("Initial partition exceeds first snapshot")
    checks = {"layout": number, "initial": [], "final": []}
    state["checks"].append(checks)
    for cells, region in zip(initial, regions, strict=True):
        for i, (a, b) in enumerate(cells):
            region.add(a, b)
            if (i == 0 and region.n == 17) or (i == 3 and region.n == 5):
                checks["initial"].append(region.check(package, False))
            if i % 500 == 0:
                record()
    for level in refine(regions, record):
        if score.calls != sum(r.calls for r in regions):
            raise ArithmeticError("GP call ledger mismatch")
        row = dict(layout=number, percent=level, geometry_error=error, score_error=None)
        if level == 100:
            checks["final"] = [r.check(package, True) for r in regions]
            row["score_error"] = max(
                x[-1] for group in checks["initial"] + checks["final"] for x in group
            )
        row.update(readout(regions))
        row["elapsed_s"] = time.monotonic() - state["start"]
        state["rows"].append(row)
        record(force=True)
        print(
            "snapshot",
            number,
            level,
            row["calls"],
            round(row["elapsed_s"], 2),
            flush=True,
        )
        # A longer prefix includes the old leaves and their replacement history.
        for j, r in enumerate(regions):
            dest = output / f"layout-{number}-region-{j}.npz"
            temp = dest.with_suffix(".tmp.npz")
            r.save(temp)
            temp.replace(dest)


def run_case(index, output, seconds):
    """Never overwrite or continue a previous attempt."""
    output.mkdir(parents=True, exist_ok=False)
    focal = index == 0
    limit = min(2400, seconds) if focal else seconds
    start = time.monotonic()
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, limit)
    state = {
        "case": ref_inputs.CASES[index]["id"],
        "start": start,
        "limit_s": limit,
        "rows": [],
        "checks": [],
        "ledger": [],
        "status": "in progress",
    }
    score = package = None
    try:
        sources = list(HERE.glob("ref_*.py")) + [
            HERE / "ref_inputs.json",
            Path(paired_fit.__file__),
            Path(paired_model.__file__),
        ]
        hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}
        state.update(
            sources=hashes,
            python=platform.python_version(),
            platform=platform.platform(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            threads={k: os.getenv(k) for k in THREADS},
        )
        if hashes["ref_inputs.json"] != MANIFEST or set(state["threads"].values()) != {
            "1"
        }:
            raise ValueError("Manifest or thread settings differ from registration")
        last = -100

        def record(force=False):
            nonlocal last
            ledger = state["ledger"][-1]
            ledger.update(calls=score.calls, checks=package.calls)
            elapsed = time.monotonic() - start
            if elapsed > limit:
                alarm()
            if elapsed - last >= 20 or force:
                last = elapsed
                state["elapsed_s"] = elapsed
                persist(output / "summary.json", state)
                print(
                    f"{elapsed:.1f}s layout {ledger['layout']} calls {score.calls} "
                    f"checks {package.calls}",
                    flush=True,
                )

        for number in (1, 2):
            score = package = None
            score = ref_inputs.make_score(index)
            package = ref_inputs.make_score(index, reference=True)
            state.update(
                bounds=score.bounds.tolist(), gap=score.gap, pixels=len(score.y)
            )
            state["ledger"].append({"layout": number})
            record(force=True)
            run_layout(score, package, number, focal, output, state, record)
            record(force=True)
        state["gate"] = decide(state["rows"], focal)
        state["status"] = "passed" if state["gate"]["passed"] else "inconclusive"
        if focal and state["gate"]["passed"]:
            tests = [
                item["pass"]
                for row in state["rows"]
                if row["percent"] == 100
                for item in row["peaks"]
            ]
            if len(tests) != 8:
                raise ArithmeticError("Missing morphology tests")
            state["morphology"] = (
                "supported"
                if all(tests)
                else "unresolved"
                if any(tests)
                else "criterion unmet"
            )
    except (Exception, KeyboardInterrupt):
        state["status"] = "inconclusive"
        state["exception"] = traceback.format_exc()
        if package is not None and state["ledger"]:
            state["ledger"][-1].update(calls=score.calls, checks=package.calls)
        state["gate"] = decide(state["rows"], focal)
        state["gate"].update(stop_study=True, passed=False)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        state["elapsed_s"] = time.monotonic() - start
        persist(output / "summary.json", state)
    print(state["status"], state["gate"], state.get("exception", ""), flush=True)
    return state


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: ref_run.py NEW_OUTPUT_DIRECTORY")
    result = run_case(0, Path(sys.argv[1]), 2400)
    sys.exit(0 if result["status"] == "passed" else 2)
