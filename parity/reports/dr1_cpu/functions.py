"""Profile complete single-worker replays, including the old GP's child processes."""

import argparse
import cProfile
import os
import pstats
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import StringIO
from multiprocessing.util import Finalize
from pathlib import Path
from unittest.mock import patch

from parity import benchmark_upstream, public_desi_benchmark, test_desi_filter_catalogue


def profile_child(directory, inherited_profile):
    # The upstream sample pool uses fork. Release the child's copy of the parent's
    # cProfile hook before registering a separate profiler for this worker.
    inherited_profile.disable()
    profile = cProfile.Profile()
    profile.enable()
    Finalize(
        None,
        profile.dump_stats,
        args=(str(directory / f"worker-{os.getpid()}.prof"),),
        exitpriority=0,
    )


def format_stats(profiles):
    stream = StringIO()
    stats = pstats.Stats(*profiles, stream=stream)
    # Print every function without exposing absolute worktree or environment paths.
    stats.files = []
    stats.sort_stats("cumulative").print_stats()
    output = stream.getvalue()
    roots = {
        Path(os.environ["GP_DLA_FINDER_REFERENCE"]).resolve(): "<upstream>",
        Path(sys.prefix).resolve(): "<venv>",
        Path(sys.base_prefix).resolve(): "<python>",
        Path.cwd().resolve(): "<repo>",
        Path.home(): "<home>",
    }
    for path in sorted(roots, key=lambda p: len(str(p)), reverse=True):
        output = output.replace(str(path) + "/", roots[path] + "/")
    return re.sub(r" at 0x[0-9A-Fa-f]+", "", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("scalar", "torch-cpu", "upstream"), required=True
    )
    parser.add_argument("--prior-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    flags = ["--workers", "1", "--out", str(args.out / "replay")]
    profile = cProfile.Profile()
    if args.backend == "upstream":
        child_pool = partial(
            ProcessPoolExecutor, initializer=profile_child, initargs=(args.out, profile)
        )
        with patch.object(
            test_desi_filter_catalogue, "ProcessPoolExecutor", child_pool
        ):
            status = profile.runcall(
                benchmark_upstream.main, [*flags, "--prior-dir", str(args.prior_dir)]
            )
    else:
        status = profile.runcall(
            public_desi_benchmark.main, [*flags, "--backend", args.backend]
        )
    if status:
        raise RuntimeError(f"{args.backend} profile failed science validation")
    sections = [f"{args.backend} | parent process\n" + format_stats([profile])]
    if args.backend == "upstream":
        children = sorted(str(p) for p in args.out.glob("worker-*.prof"))
        if not children:
            raise RuntimeError("missing native upstream child-process profiles")
        sections.append(
            f"upstream | {len(children)} child process profiles combined\n"
            + format_stats(children)
        )
    (args.out / "functions.txt").write_text("\n".join(sections))


if __name__ == "__main__":
    main()
