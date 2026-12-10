"""Measure inclusive production-stage wall times without a global trace hook."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from parity import likelihood_checks, public_desi_benchmark

from gp_dla_finder import finder, multi
from gp_dla_finder.gp import evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("scalar", "torch-cpu"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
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
        if opts.backend == "torch-cpu":
            backend = import_module("gp_dla_finder.gp._torch_likelihood")
            prepare = timed(backend.prepare_profile_likelihood)

            def prepare_scores(*args, **kwargs):
                return timed(prepare(*args, **kwargs), "score")

            replace(backend, "prepare_profile_likelihood", prepare_scores)
        args = [
            "--backend",
            opts.backend,
            "--workers",
            "1",
            "--out",
            str(opts.out),
        ]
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
    (opts.out / "stages.json").write_text(json.dumps(dict(totals), indent=2) + "\n")


if __name__ == "__main__":
    main()
