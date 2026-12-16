"""Controlled replay of the CPU mock production's resampling through the unchanged Finder.

    python -B kit/replay_mock.py --mock KEY --position P --out DIR [--backend scalar|torch-cpu]
        [--workers N] [--targets TARGETID ...] [--all]

The legacy pipeline draws the partners of absorbers 2 to 4 from an unseeded global random stream, so
its M2 to M4 evidences cannot be reproduced from a seed. It does store what it drew: the processed
file holds ``base_sample_inds`` (the resampled grid indices of each rung) and
``sample_log_likelihoods_dla`` (every per-sample score of every rung). This tool hands the stored
indices to the Finder in place of its own seeded stream and compares, per sightline:

  replay  the Finder scoring the legacy file's own draws. If the port is faithful, evidences, the
          per-sample scores of every rung, the selected model and the reported absorbers agree with
          the stored legacy values to numerical precision. That isolates the random stream as the
          only source of a production-level difference.
  seed    the Finder with its production stream (seed 0), on the same inputs. Its difference from the
          legacy file is then the effect of a different draw, not of a different calculation.

Nothing in the estimator changes. The Finder exposes the resampler as a callable
(``multi.seeded_resampler``); the replay substitutes one that returns the stored rows, and two
wrappers record the per-sample scores on their way through. A replay that asks for a rung the legacy
run never drew is reported (``replay_exhausted``), not papered over.

By default only sightlines whose legacy run went past one absorber are replayed (the others have no
resampling); ``--all`` replays every sightline, which checks the deterministic rungs everywhere.
Inputs come from the verified reader (kit/desi_reader.py --mock), as in kit/run_mock.py.
Writes DIR/replay.json.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import run_mock  # same directory: reader subprocess, pins, science configuration, worker set-up

import numpy as np


def sample_agreement(ours, legacy):
    """Compare two per-sample score arrays where NaN means "not evaluated"."""
    a, b = np.isfinite(ours), np.isfinite(legacy)
    both = a & b
    return {
        "n_both": int(both.sum()), "n_only_finder": int((a & ~b).sum()), "n_only_legacy": int((b & ~a).sum()),
        "max_abs_delta": float(np.max(np.abs(ours[both] - legacy[both]))) if both.any() else None,
    }


def run_once(spectrum, targetid, rows):
    """One Finder run; ``rows`` replays stored draws, None keeps the Finder's own stream."""
    from gp_dla_finder import finder, multi

    seen = {"rungs": [], "draws": 0, "exhausted": False}
    ladder_fit, rungs = finder.fit_multi_absorber_ladder, multi.multi_absorber_rungs

    def recording_fit(prepared, assembled, grid, config, log_null, log_one, samples, priors):
        try:
            return ladder_fit(prepared, assembled, grid, config, log_null, log_one, samples, priors)
        finally:
            seen["one"] = np.array(samples)  # FILTER extends the M1 scores in place

    def recording_rungs(*args, **kwargs):
        for evidence, scores, indices in rungs(*args, **kwargs):
            seen["rungs"].append(np.array(scores))
            yield evidence, scores, indices

    def replayed(seed):
        def resample(weights, size):
            row = seen["draws"]
            seen["draws"] += 1
            # a rung the legacy run never reached keeps its initial all-zero row
            if row >= len(rows) or not rows[row].any():
                seen["exhausted"] = True
                return np.zeros(size, dtype=np.intp)
            return rows[row].astype(np.intp)

        return resample

    patches = [patch.object(finder, "fit_multi_absorber_ladder", recording_fit),
               patch.object(multi, "multi_absorber_rungs", recording_rungs)]
    if rows is not None:
        patches.append(patch.object(multi, "seeded_resampler", replayed))
    for item in patches:
        item.start()
    try:
        result = run_mock._finder.run(spectrum, targetid=targetid)
    finally:
        for item in patches:
            item.stop()
    return result, seen


def replay_target(job):
    from gp_dla_finder.gp.spectrum import Spectrum

    wave, flux, ivar, z_qso, pixel_mask, targetid, legacy = job
    spectrum = Spectrum(wave, flux, ivar, z_qso, pixel_mask)
    legacy_evidences = np.concatenate(([legacy["log_likelihoods_no_dla"]], legacy["log_likelihoods_dla"]))
    keep = np.isfinite(legacy["MAP_z_dlas"]) & (legacy["MAP_z_dlas"] > 0)
    record = {
        "targetid": targetid,
        "legacy": {
            "log_evidences": legacy_evidences.tolist(),
            "model_posteriors": legacy["model_posteriors"].tolist(),
            "absorbers": sorted(zip(legacy["MAP_z_dlas"][keep].tolist(), legacy["MAP_log_nhis"][keep].tolist())),
        },
    }
    for mode, rows in (("replay", legacy["base_sample_inds"]), ("seed", None)):
        result, seen = run_once(spectrum, targetid, rows)
        ours = np.array(result.ladder.log_evidences if result.ladder else [np.nan] * len(legacy_evidences))
        with np.errstate(invalid="ignore"):
            delta = ours - legacy_evidences
        scores = [seen.get("one")] + seen["rungs"]
        record[mode] = {
            "status": result.status,
            "log_evidences": ours.tolist(),
            "delta_log_evidences": delta.tolist(),
            "same_rungs_evaluated": bool(np.array_equal(np.isfinite(ours), np.isfinite(legacy_evidences))),
            "selected_model": result.ladder.selected_model if result.ladder else None,
            "model_posteriors": list(result.ladder.model_posteriors) if result.ladder else None,
            "absorbers": sorted((c.grid_z_abs, c.grid_log_nhi) for c in result.absorber_candidates),
            "samples": [sample_agreement(s, legacy["sample_log_likelihoods_dla"][:, k])
                        for k, s in enumerate(scores) if s is not None],
            "draws": seen["draws"], "replay_exhausted": seen["exhausted"],
        }
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", required=True, metavar="KEY")
    ap.add_argument("--position", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", default="scalar", choices=("scalar", "torch-cpu"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--targets", type=int, nargs="+", help="only these TARGETIDs")
    ap.add_argument("--all", action="store_true", help="also sightlines whose legacy run stopped at one absorber")
    args = ap.parse_args(argv)
    import h5py

    p = run_mock.pins()
    grid_path = Path(p["CONVERTED_GRID_NPZ"])
    if run_mock.sha256(grid_path) != p["CONVERTED_GRID_NPZ_SHA256"]:
        raise SystemExit("converted sampling grid differs from its pin")
    args.out.mkdir(parents=True, exist_ok=True)
    arrays, info = run_mock.read_position(args.mock, args.position, args.out, 0)
    stored = Path(p[f"MOCK_{args.mock}_CPU_PROCESSED"]) / f"processed-{Path(info['coadd']['path']).stem}.h5"
    names = ("log_likelihoods_no_dla", "log_likelihoods_dla", "model_posteriors", "MAP_z_dlas", "MAP_log_nhis",
             "base_sample_inds", "sample_log_likelihoods_dla")
    jobs = []
    with h5py.File(stored, "r") as h5:
        if not np.array_equal(h5["target_ids"][()], arrays["targetid"]):
            raise SystemExit(f"{stored.name} does not hold the reader's targets in the reader's order")
        climbed = np.isfinite(h5["log_likelihoods_dla"][:, 1])
        for i, tid in enumerate(arrays["targetid"]):
            if (args.targets and int(tid) not in args.targets) or not (args.all or args.targets or climbed[i]):
                continue
            legacy = {name: h5[name][i] for name in names}
            jobs.append((arrays["wave"], arrays["flux"][i], arrays["ivar"][i], float(arrays["z_qso"][i]),
                         arrays["pixel_mask"][i], int(tid), legacy))
    config = run_mock.science_config(p["CONVERTED_GRID_NAME"], args.backend, args.batch_size, "numpy")
    print(f"{len(jobs)} of {len(arrays['targetid'])} sightlines; legacy file {stored.name}; config {config.digest}",
          flush=True)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=run_mock.initialize_worker,
                             initargs=(config, grid_path, None)) as pool:
        records = list(pool.map(replay_target, jobs, chunksize=1))
    report = {
        "tool": "kit/replay_mock.py", "mock": args.mock, "position": args.position, "backend": args.backend,
        "config_digest": config.digest, "legacy_file": {"name": stored.name, "sha256": run_mock.sha256(stored)},
        "spectra_file": info["coadd"], "n_sightlines_in_file": int(len(arrays["targetid"])), "targets": records,
    }
    (args.out / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    for r in records:
        for mode in ("replay", "seed"):
            m = r[mode]
            worst = max((s["max_abs_delta"] or 0.0 for s in m["samples"]), default=0.0)
            print(f"{r['targetid']} {mode:6s} d(logZ)={np.array2string(np.array(m['delta_log_evidences']), precision=3)} "
                  f"per-sample max|d|={worst:.2e} selected={m['selected_model']} "
                  f"absorbers_equal={m['absorbers'] == r['legacy']['absorbers']} exhausted={m['replay_exhausted']}",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
