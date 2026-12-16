"""Time absorber-profile construction: NumPy on the host against the torch backend.

    python -m parity.voigt_benchmark --out DIR [--devices cpu cuda] [--samples 2048]

Kernel timing only, on identical float64 inputs for every backend: the eight
representative DR1 fixture spectra under the frozen science configuration, and
the first ``--samples`` (redshift, N_HI) pairs of each spectrum's sample grid.

``numpy``
    One profile per call on the host, ``gp.evidence._absorber_profile``: the
    production path of ``voigt_backend="numpy"``.
``torch`` on each requested device
    One batch per call, ``_torch_voigt.prepare_absorber_profiles``: the
    production path of ``voigt_backend="torch"``. Timed at each batch size,
    after one untimed warm-up pass, with the device synchronised before the
    clock is read.

Not timed: the likelihood, stacking the NumPy profiles and copying them to the
device (both needed only by the NumPy path), and copying results to the host.
The report gives seconds per profile, the speedup over NumPy, and the largest
absolute difference of each torch result from the NumPy profiles.

A single process has the node's shared cache and memory bandwidth to itself,
which a production node with one worker per core does not allow. To time the
CPU kernel as production runs it, start as many copies of this command at the
same moment as there are workers. ``--cpu-absorbers-per-call`` overrides
``_torch_voigt._CPU_ABSORBERS_PER_CALL`` for that purpose: it is how the
constant is chosen, not a production setting.
"""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from parity.public_desi import backend_config, read_manifest, read_spectrum

from gp_dla_finder import _torch_voigt
from gp_dla_finder._torch_voigt import prepare_absorber_profiles
from gp_dla_finder.finder import Finder
from gp_dla_finder.gp import evidence
from gp_dla_finder.gp.spectrum import prepare_spectrum


def torch_pass(build, redshifts, nhis, size, device):
    """Build every profile once in batches; return (seconds, profiles on the host)."""
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    parts = [
        build(redshifts[i : i + size][None], nhis[i : i + size][None])
        for i in range(0, len(nhis), size)
    ]
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    return seconds, torch.cat(parts).cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--devices", nargs="+", default=["cpu"], choices=("cpu", "cuda")
    )
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[256, 1024])
    parser.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--cpu-absorbers-per-call",
        type=int,
        help="override the CPU kernel's absorbers per call for this timing",
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.cpu_absorbers_per_call is not None:
        _torch_voigt._CPU_ABSORBERS_PER_CALL = args.cpu_absorbers_per_call
    manifest, config = read_manifest()
    targets = [t for t in manifest["targets"] if t["representative"]]
    reference = Finder(config)
    rows = []
    for target in targets:
        prepared = prepare_spectrum(read_spectrum(target), reference.model, config)
        redshifts = reference.grid.sample_redshifts(
            *evidence.absorber_search_window(prepared, config)
        )[: args.samples]
        nhis = reference.grid.nhi_samples[: args.samples]
        timings = []
        for _ in range(args.repeats):
            start = perf_counter()
            expected = np.stack(
                [
                    evidence._absorber_profile(prepared, config, z, nhi)
                    for z, nhi in zip(redshifts, nhis, strict=True)
                ]
            )
            timings.append(perf_counter() - start)
        numpy_seconds = float(np.median(timings)) / len(nhis)
        row = {
            "targetid": target["targetid"],
            "pixels": int(expected.shape[1]),
            "profiles": len(nhis),
            "numpy_seconds_per_profile": numpy_seconds,
            "torch": [],
        }
        for device in args.devices:
            cfg = backend_config(
                config, "a100" if device == "cuda" else "torch-cpu", 256, "torch"
            )
            build = prepare_absorber_profiles(prepared, cfg)
            for size in args.batch_sizes:
                torch_pass(build, redshifts, nhis, size, device)  # warm-up
                passes = [
                    torch_pass(build, redshifts, nhis, size, device)
                    for _ in range(args.repeats)
                ]
                seconds = float(np.median([s for s, _ in passes])) / len(nhis)
                row["torch"].append(
                    {
                        "device": device,
                        "batch_size": size,
                        "seconds_per_profile": seconds,
                        "speedup_over_numpy": numpy_seconds / seconds,
                        "max_abs_difference": float(
                            np.max(np.abs(passes[-1][1] - expected))
                        ),
                    }
                )
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {
        "manifest_sha256": manifest.get("manifest_sha256"),
        "host": platform.node(),
        "machine": platform.processor() or platform.machine(),
        "torch": str(torch.__version__),
        "torch_threads": args.threads,
        "cpu_absorbers_per_call": _torch_voigt._CPU_ABSORBERS_PER_CALL,
        "cuda_device": torch.cuda.get_device_name() if "cuda" in args.devices else None,
        "dtype": "float64",
        "samples": args.samples,
        "repeats": args.repeats,
        "targets": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "voigt_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
