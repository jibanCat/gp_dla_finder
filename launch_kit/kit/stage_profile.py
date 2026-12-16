"""Inclusive stage timings and call counts for one worker, including the CUDA backend.

Kit-side extension of the frozen Finder script ``parity/profile_desi_stages.py`` at
963b4fd (git blob of origin recorded in KIT_MANIFEST.md). The instrumented functions,
the timing method (perf_counter_ns wrappers, no trace hook) and the replay
(``parity.public_desi_benchmark`` with one worker on the eight representative DR1 targets)
are unchanged. Two additions only:

* ``--backend a100`` is accepted. Run it with exactly one visible A100
  (``CUDA_VISIBLE_DEVICES=<ordinal>``) so the single worker runs in-process and the
  wrappers see every call.
* Call counts are reported next to times for every instrumented stage, so backends can be
  compared at identical work (same number of likelihood, scoring and Voigt calls). A
  difference in counts would mean a change in the algorithm's path, not in speed.
* ``--voigt-backend torch`` (a checkout that has the torch Voigt backend) builds profiles in
  batches on the likelihood device. Those calls are timed as ``torch_voigt_batches``. On CUDA
  that is the host time to launch the kernels, not their device time; ``run`` and the replay
  time remain the end-to-end measures.

The frozen Finder checkout is imported, never modified.
"""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("scalar", "torch-cpu", "a100"), required=True
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--voigt-backend", default="numpy")
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()

    from parity import likelihood_checks, public_desi_benchmark

    from gp_dla_finder import finder, multi
    from gp_dla_finder.gp import evidence

    totals = defaultdict(lambda: {"calls": 0, "nanoseconds": 0})

    def timed(function, name=None):
        entry = totals[name or function.__name__]

        @wraps(function)
        def call(*args, **kwargs):
            start = perf_counter_ns()
            try:
                return function(*args, **kwargs)
            finally:
                entry["nanoseconds"] += perf_counter_ns() - start
                entry["calls"] += 1

        return call

    if opts.backend == "a100":
        import torch

        if torch.cuda.device_count() != 1:
            parser.error("run --backend a100 with exactly one visible A100")

    voigt = import_module("gp_dla_finder.voigt")
    with ExitStack() as stack:

        def replace(obj, name, method):
            stack.enter_context(patch.object(obj, name, method))

        for obj, name in (
            (finder.Finder, "run"),
            (finder, "fit_tau_0"),
            (finder, "one_absorber_log_evidence"),
            (multi, "_refine_filter_scan"),
            (evidence, "_score_profiles"),
            (evidence, "log_mvnpdf_low_rank"),
            (likelihood_checks, "write_legacy_catalogue"),
        ):
            replace(obj, name, timed(getattr(obj, name)))
        profile = timed(voigt.voigt_absorption)
        replace(voigt, "voigt_absorption", profile)
        replace(evidence, "voigt_absorption", profile)
        rungs = multi.multi_absorber_rungs

        def timed_rungs(*args, **kwargs):
            advance = timed(rungs(*args, **kwargs).__next__, "multi_absorber_rungs")
            while True:
                try:
                    result = advance()
                except StopIteration:
                    return
                yield result

        replace(multi, "multi_absorber_rungs", timed_rungs)
        if opts.backend in ("torch-cpu", "a100"):
            backend = import_module("gp_dla_finder.gp._torch_likelihood")
            prepare = timed(backend.prepare_profile_likelihood)

            def prepare_scores(*args, **kwargs):
                return timed(prepare(*args, **kwargs), "score")

            replace(backend, "prepare_profile_likelihood", prepare_scores)
        if opts.voigt_backend == "torch":
            torch_voigt = import_module("gp_dla_finder._torch_voigt")
            prepare_profiles = torch_voigt.prepare_absorber_profiles

            def prepare_batches(*args, **kwargs):
                return timed(prepare_profiles(*args, **kwargs), "torch_voigt_batches")

            replace(torch_voigt, "prepare_absorber_profiles", prepare_batches)
        args = ["--backend", opts.backend, "--batch-size", str(opts.batch_size)]
        if opts.voigt_backend != "numpy":
            args += ["--voigt-backend", opts.voigt_backend]
        args += ["--workers", "1", "--out", str(opts.out)]
        if public_desi_benchmark.main(args):
            raise RuntimeError("production replay failed")
    measured = json.loads((opts.out / "benchmark.json").read_text())
    count = measured["completed"]
    if (
        not measured["passed"]
        or totals["run"]["calls"] != count
        or totals["_score_profiles"]["calls"] < count
    ):
        raise RuntimeError("incomplete stage profile")
    record = {
        "backend": opts.backend,
        "batch_size": opts.batch_size if opts.backend != "scalar" else None,
        "voigt_backend": opts.voigt_backend,
        "completed": count,
        "replay_seconds": measured["seconds"],
        "stages": dict(totals),
    }
    (opts.out / "stages.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
