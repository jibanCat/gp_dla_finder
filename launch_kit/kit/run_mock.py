"""Node runner of the mock campaign: the Finder on whole mock files, on one node.

    python -B kit/run_mock.py --mock KEY --positions A:B --out DIR --backend a100 --workers-per-gpu 12
    python -B kit/run_mock.py --mock KEY --positions A:B --out DIR --backend torch-cpu --workers 2 \\
        [--max-targets N]                                   # a few spectra, for a login-node check
    python -B kit/run_mock.py ... --backend scalar --workers N     # the scalar CPU reference of stage M1

Run it in the runtime venv with the Finder checkout importable (PYTHONPATH=<checkout>/src:<checkout>),
inside ONE srun step of a one-node job. Concurrent srun steps of one job stall on this system, so
the parallelism is a pool of worker processes, as in parity/public_desi_benchmark.py.

Per position (an index into the mock's sorted spectra-16 file list, exactly as in the CPU pipeline):
  read    kit/desi_reader.py --mock runs under the pinned DESI stack in a subprocess (that stack and
          the runtime venv are different Python environments) and writes the arrays the legacy
          pipeline hands to inference. The reader is verified bitwise against that pipeline
          (kit/verify_reader.py --mock). The next position is read while the current one is scored.
  score   every target through Finder.run in persistent workers: one Finder per worker, workers
          spread evenly over the visible GPUs. Results keep the reader's order.
  write   DIR/dlacat-<release>-mockcat-<p>-<p+1>.fits   legacy 17-column DLACAT, one row per absorber
                                                       of the selected model (the legacy rule)
          DIR/gpdlf-<release>-mockcat-<p>-<p+1>.fits    the Finder's own catalogue: per-spectrum and
                                                       per-model tables with status and evidences
          DIR/processed/processed-spectra-16-<hp>.h5    one row per spectrum handed to inference
          DIR/receipts/position-<p>.json                written last
A position whose receipt exists and whose outputs hash to the recorded values is skipped, so a job
that ran out of time is resumed by submitting the same command again.

Science configuration: the configuration of the Finder's frozen parity manifest (the one qualified
on the A100: 50,000 samples, FILTER, up to four absorbers, tau-EB), with two changes only. The
sampling grid is the deployed production grid (CONVERTED_GRID_NPZ in pins.env, bitwise equal to the
grid of the CPU mock production), and the likelihood backend is the one chosen here. The Voigt
backend stays "numpy" unless --voigt-backend names one the checkout provides.

The processed file uses the legacy dataset names where the Finder reports the corresponding
quantity (target_ids, z_qsos, model_posteriors, log_likelihoods_no_dla, log_likelihoods_dla, p_dlas,
p_no_dlas). That the values correspond is what stage M1 of docs/MOCK_QUALIFICATION_PLAN.md tests;
it is not assumed here. The legacy per-sample arrays are not written.
"""

import argparse
import copyreg
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

# One thread per worker: the pool is the parallelism. Set before numpy is imported anywhere.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

KIT = Path(__file__).resolve().parents[1]


def _proxy(mapping):
    return types.MappingProxyType(mapping)


# A Finder Result freezes its provenance as read-only mapping proxies, which pickle refuses.
# Workers return whole Results, so teach pickle to rebuild a proxy from a copy of its mapping.
# Catalogues written from results that crossed the process boundary are byte-identical.
copyreg.pickle(types.MappingProxyType, lambda proxy: (_proxy, (dict(proxy),)))


def pins():
    out = {}
    for line in (KIT / "pins.env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out[key] = value.strip().strip('"')
    return out


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def science_config(grid_name, backend, batch_size, voigt_backend, seed=0):
    """The frozen manifest's configuration on the deployed grid and the chosen backend.

    ``seed`` feeds the resampling stream of the M2 to M4 rungs (one fresh stream per spectrum).
    Production uses 0; other values exist to measure how much those rungs move with the stream.
    """
    from parity.public_desi import read_manifest

    _, config = read_manifest()  # checks the packaged assets and the scalar digest
    changes = {"sample_grid": grid_name, "voigt_backend": voigt_backend, "seed": seed}
    if backend != "scalar":
        changes.update(
            likelihood_backend="torch",
            likelihood_device="cuda" if backend == "a100" else "cpu",
            likelihood_batch_size=batch_size,
        )
    return config.replace(**changes)  # one step: the configuration validates the combination


def initialize_worker(config, grid_path, devices):
    """One persistent Finder per worker, bound to one CUDA device when there is one."""
    global _finder
    import torch
    from gp_dla_finder import load_sample_grid
    from gp_dla_finder.finder import Finder

    torch.set_num_threads(1)
    if config.likelihood_device == "cuda":
        torch.cuda.set_device(devices.get())
    _finder = Finder(config, grid=load_sample_grid(path=grid_path))


def run_target(job):
    from gp_dla_finder.gp.spectrum import Spectrum

    wave, flux, ivar, z_qso, pixel_mask, targetid = job
    return _finder.run(Spectrum(wave, flux, ivar, z_qso, pixel_mask), targetid=targetid)


def read_position(mock, position, workdir, max_targets):
    """Run the verified reader in a clean login shell; return (arrays, reader provenance)."""
    out = workdir / f"reader-{position}"
    shutil.rmtree(out, ignore_errors=True)
    command = [str(KIT / "bin/desi_py.sh"), str(KIT / "kit/desi_reader.py"), "--mock", mock,
               "--position", str(position), "--out", str(out)]
    if max_targets:
        command += ["--max-targets", str(max_targets)]
    # The DESI stack must not inherit the runtime venv; a login shell provides the module command.
    # SHELL and NERSC_HOST are passed because the DESI environment script branches on them and a
    # login shell does not set them.
    clean = {"HOME": os.environ["HOME"], "USER": os.environ.get("USER", ""), "PATH": "/usr/bin:/bin",
             "SHELL": "/bin/bash", "NERSC_HOST": os.environ["NERSC_HOST"]}
    done = subprocess.run(["bash", "-lc", 'exec "$@"', "reader", *command], env=clean,
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if done.returncode:
        raise RuntimeError(f"reader failed for position {position}:\n{done.stderr[-2000:]}")
    arrays = dict(np.load(out / "reader.npz"))
    info = json.loads((out / "reader.json").read_text())
    shutil.rmtree(out)
    return arrays, info


def write_processed(path, arrays, results):
    """Per-spectrum record under the legacy dataset names (see the module docstring)."""
    import h5py

    n, depth = len(results), max((len(r.ladder.log_evidences) for r in results if r.ladder), default=1)
    evidences = np.full((n, depth), np.nan)
    posteriors = np.full((n, depth), np.nan)
    for i, result in enumerate(results):
        if result.ladder is not None:
            evidences[i, : len(result.ladder.log_evidences)] = result.ladder.log_evidences
            posteriors[i, : len(result.ladder.model_posteriors)] = result.ladder.model_posteriors
    with h5py.File(path, "w") as h5:
        h5["target_ids"] = arrays["targetid"]
        h5["z_qsos"] = arrays["z_qso"]
        h5["snrs"] = arrays["snr_redside"]
        h5["snrs_blue"] = arrays["snr_forest"]
        h5["model_posteriors"] = posteriors
        h5["log_likelihoods_no_dla"] = evidences[:, 0]
        h5["log_likelihoods_dla"] = evidences[:, 1:]
        h5["p_dlas"] = np.array([r.p_absorber for r in results])
        h5["p_no_dlas"] = np.array([r.p_null for r in results])
        h5["status"] = np.array([r.status.encode() for r in results])


def is_done(receipt_path, out):
    """A receipt counts only while every output it lists still hashes to its recorded value."""
    try:
        receipt = json.loads(receipt_path.read_text())
        return all(sha256(out / name) == digest for name, digest in receipt["outputs"].items())
    except (OSError, ValueError, KeyError):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", required=True, metavar="KEY", help="the mock pinned as MOCK_<KEY>_DIR")
    ap.add_argument("--positions", required=True, metavar="A:B[:STEP]",
                    help="half-open range of file positions, optionally every STEP-th")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", required=True, choices=("a100", "torch-cpu", "scalar"))
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--workers", type=int, help="total workers (torch-cpu, scalar)")
    group.add_argument("--workers-per-gpu", type=int, help="workers on each visible GPU (a100)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--voigt-backend", default="numpy")
    ap.add_argument("--seed", type=int, default=0, help="resampling seed of the M2 to M4 rungs; production is 0")
    ap.add_argument("--max-targets", type=int, default=0, help="first N selected targets of each position; testing only")
    ap.add_argument("--stop-after-minutes", type=float, default=0.0,
                    help="start no new position after this many minutes; the rest is left for a resubmission")
    args = ap.parse_args(argv)
    p = pins()
    positions = range(*(int(v) for v in args.positions.split(":")))
    release = p[f"MOCK_{args.mock}_RELEASE"]
    grid_path = Path(p["CONVERTED_GRID_NPZ"])
    if sha256(grid_path) != p["CONVERTED_GRID_NPZ_SHA256"]:
        raise SystemExit("converted sampling grid differs from its pin")

    from gp_dla_finder.finder import results_to_catalogue
    from gp_dla_finder.io.fits import write_catalogue, write_legacy_catalogue

    config = science_config(p["CONVERTED_GRID_NAME"], args.backend, args.batch_size, args.voigt_backend, args.seed)
    ctx = multiprocessing.get_context("spawn")
    devices = None
    if args.backend == "a100":
        import torch

        if args.workers_per_gpu is None:
            ap.error("the a100 backend takes --workers-per-gpu")
        n_gpu = torch.cuda.device_count()
        if n_gpu == 0:
            raise SystemExit("no CUDA device is visible")
        workers = n_gpu * args.workers_per_gpu
        devices = ctx.SimpleQueue()
        for device in list(range(n_gpu)) * args.workers_per_gpu:
            devices.put(device)
    elif args.workers is None:
        ap.error("the CPU backends take --workers")
    else:
        workers = args.workers

    for sub in ("processed", "receipts", "work"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    todo = [q for q in positions if not is_done(args.out / "receipts" / f"position-{q}.json", args.out)]
    print(f"positions {args.positions}: {len(positions) - len(todo)} already done, {len(todo)} to run; "
          f"{workers} workers; config {config.digest}", flush=True)
    started = time.time()
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=initialize_worker,
                             initargs=(config, grid_path, devices)) as pool, ThreadPoolExecutor(1) as reader:
        def read(q):
            return reader.submit(read_position, args.mock, q, args.out / "work", args.max_targets)

        ahead = read(todo[0]) if todo else None
        for k, position in enumerate(todo):
            arrays, info = ahead.result()
            stop = args.stop_after_minutes and (time.time() - started) / 60 > args.stop_after_minutes
            if stop:
                print(f"time guard: stopping before position {position}", flush=True)
                break
            ahead = read(todo[k + 1]) if k + 1 < len(todo) else None
            t0 = time.time()
            jobs = [(arrays["wave"], arrays["flux"][i], arrays["ivar"][i], float(arrays["z_qso"][i]),
                     arrays["pixel_mask"][i], int(tid)) for i, tid in enumerate(arrays["targetid"])]
            results = list(pool.map(run_target, jobs, chunksize=1))
            seconds = time.time() - t0

            pixel = Path(info["coadd"]["path"]).stem.rsplit("-", 1)[-1]
            names = {
                "legacy": f"dlacat-{release}-mockcat-{position}-{position + 1}.fits",
                "finder": f"gpdlf-{release}-mockcat-{position}-{position + 1}.fits",
                "processed": f"processed/processed-spectra-16-{pixel}.h5",
            }
            for name in names.values():
                (args.out / name).unlink(missing_ok=True)
            sky = {int(t): (float(a), float(d)) for t, a, d in zip(arrays["targetid"], arrays["ra"], arrays["dec"])}
            # Threshold 0: a row for every absorber of the selected model, whatever its posterior,
            # as the legacy catalogue has. Selection cuts belong to the scorer.
            catalogue = results_to_catalogue(results, detection_threshold=0.0, sky_coordinates=sky)
            write_legacy_catalogue(args.out / names["legacy"], catalogue)
            write_catalogue(args.out / names["finder"], catalogue)
            write_processed(args.out / names["processed"], arrays, results)

            statuses = sorted({r.status for r in results})
            receipt = {
                "tool": "kit/run_mock.py", "mock": args.mock, "position": position, "healpix": int(pixel),
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename,
                "spectra_file": info["coadd"], "reader": info,
                "n_selected": int(len(arrays["selected_targetid"])), "n_scored": len(results),
                "not_scored": {str(t): str(s) for t, s in zip(arrays["selected_targetid"], arrays["status"]) if s != "ok"},
                "status_counts": {s: sum(r.status == s for r in results) for s in statuses},
                "n_absorber_rows": len(catalogue.absorbers),
                "backend": args.backend, "voigt_backend": args.voigt_backend, "seed": args.seed,
                "workers": workers, "batch_size": args.batch_size,
                "max_targets": args.max_targets, "config_digest": config.digest,
                "finder_provenance": {k: v for k, v in results[0].provenance.items()
                                      if isinstance(v, (str, int, float, bool))} if results else {},
                "finder_source": str(Path(sys.modules["gp_dla_finder"].__file__).resolve().parent),
                "sampling_grid_sha256": p["CONVERTED_GRID_NPZ_SHA256"],
                "seconds_scoring": seconds,
                "outputs": {name: sha256(args.out / name) for name in names.values()},
            }
            path = args.out / "receipts" / f"position-{position}.json"
            path.with_suffix(".tmp").write_text(json.dumps(receipt, indent=2) + "\n")
            os.replace(path.with_suffix(".tmp"), path)
            print(f"position {position} (healpix {pixel}): {len(results)} spectra in {seconds:.1f} s, "
                  f"{receipt['status_counts']}, {len(catalogue.absorbers)} absorber rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
