"""How much the multi-absorber rungs move with the resampling stream: several runs, same sightlines.

    python -B kit/mock_seed_stability.py --runs DIR [DIR ...] [--catalogues DIR [DIR ...]] --out FILE.json

Each DIR holds processed-spectra-16-<hp>.h5 files (directly or under processed/) of the same mock
files: Finder runs that differ in --seed only (kit/run_mock.py), and optionally the CPU production,
whose unseeded draw is one more realization of the same estimator (kit/replay_mock.py shows that).
--catalogues names, in the same order, where each run's dlacat-*-mockcat-*.fits are (default: DIR).

Nothing here is a gate. The null and one-absorber rungs do not use the stream and are compared
elsewhere (kit/compare_mock_runs.py); this reports, over the sightlines that go past one absorber
in any run, the spread between runs of
  * the log evidence of M2, M3 and M4 (range and standard deviation per sightline),
  * the absorber probability 1 - P(null) and decisions at the Finder's selection cuts,
  * the selected model and the number of catalogue rows,
  * the reported redshift and column density of each absorber (rows matched in redshift order, on
    sightlines where every run reports the same number of rows).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import run_mock  # same directory: pins
from compare_mock_runs import catalogue_rows, ladder


def spread(values):
    """Median, 90th percentile and maximum of a non-negative per-item spread."""
    values = np.asarray(values, float)
    if not values.size:
        return {"n": 0}
    return {"n": int(values.size), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "max": float(values.max())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--catalogues", type=Path, nargs="+")
    ap.add_argument("--dla-log-nhi", type=float, default=20.3, help="column-density floor of the DLA counts")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    import h5py

    if len(args.runs) < 2 or (args.catalogues and len(args.catalogues) != len(args.runs)):
        ap.error("give at least two runs, and one catalogue directory per run if any")
    scope = {}
    exec((Path(run_mock.pins()["FINDER_CHECKOUT"]) / "parity/likelihood_tolerances.py").read_text(), scope)
    cuts = scope["SELECTION_CUTS"]
    processed = [run / "processed" if (run / "processed").is_dir() else run for run in args.runs]
    names = sorted(path.name for path in processed[0].glob("processed-spectra-16-*.h5"))
    evidences, posteriors, ids = [], [], None
    for directory in processed:
        e, p, t = [], [], []
        for name in names:
            with h5py.File(directory / name, "r") as h5:
                values = ladder(h5)
                e.append(values[0])
                p.append(values[1])
                t.append(h5["target_ids"][()])
        t = np.concatenate(t)
        if ids is not None and not np.array_equal(ids, t):
            raise SystemExit(f"{directory} holds different targets or orders")
        ids = t
        evidences.append(np.vstack(e))
        posteriors.append(np.vstack(p))
    evidences, posteriors = np.array(evidences), np.array(posteriors)  # (run, sightline, rung)

    climbed = np.isfinite(evidences[:, :, 2]).any(0)
    depth = np.isfinite(evidences).sum(2)
    selected = np.nanargmax(np.nan_to_num(posteriors, nan=-1.0), 2)
    p_absorber = 1.0 - np.nan_to_num(posteriors[:, :, 0], nan=0.0)
    rungs = {}
    for k in range(2, evidences.shape[2]):
        everywhere = np.isfinite(evidences[:, :, k]).all(0)
        values = evidences[:, everywhere, k]
        rungs[f"M{k}"] = {"range": spread(values.max(0) - values.min(0)),
                          "std": spread(values.std(0, ddof=1))}
    rows = [catalogue_rows(directory, ids) for directory in (args.catalogues or args.runs)]
    n_rows = np.array([[len(r.get(int(t), [])) for t in ids] for r in rows])
    matched = climbed & (n_rows.max(0) == n_rows.min(0)) & (n_rows[0] > 0)
    dz, dn = [], []
    for i in np.flatnonzero(matched):
        table = np.array([r[int(ids[i])] for r in rows])  # (run, absorber, [z, log NHI, P])
        dz.extend(table[:, :, 0].max(0) - table[:, :, 0].min(0))
        dn.extend(table[:, :, 1].max(0) - table[:, :, 1].min(0))
    dz, dn = np.array(dz), np.array(dn)
    dla = [[row for t in ids for row in r.get(int(t), []) if row[1] >= args.dla_log_nhi] for r in rows]
    report = {
        "tool": "kit/mock_seed_stability.py", "runs": [str(run) for run in args.runs], "files": names,
        "sightlines": int(len(ids)), "past_one_absorber_in_any_run": int(climbed.sum()),
        "rungs_evaluated_differ": int((depth.max(0) != depth.min(0)).sum()),
        "log_evidence_spread_between_runs": rungs,
        "p_absorber_range": spread((p_absorber.max(0) - p_absorber.min(0))[climbed]),
        "decision_changes_at_cut": {str(c): int(((p_absorber > c).max(0) != (p_absorber > c).min(0)).sum()) for c in cuts},
        "selected_model_differs": int((selected.max(0) != selected.min(0)).sum()),
        "selected_models_where_different": [selected[:, i].tolist() for i in np.flatnonzero(selected.max(0) != selected.min(0))],
        "catalogue_rows_per_run": n_rows.sum(1).tolist(),
        "sightlines_with_different_row_counts": int((n_rows.max(0) != n_rows.min(0)).sum()),
        "absorbers_matched": {"n": int(dz.size), "z_range": spread(dz), "log_nhi_range": spread(dn),
                              "identical_in_all_runs": int(((dz == 0) & (dn == 0)).sum()),
                              "within_dz_0.002_and_0.1_dex": float(((dz < 0.002) & (dn < 0.1)).mean()) if dz.size else None,
                              "within_dz_0.01_and_0.3_dex": float(((dz < 0.01) & (dn < 0.3)).mean()) if dz.size else None},
        "dla_rows_per_run": {"log_nhi_floor": args.dla_log_nhi, "all": [len(d) for d in dla],
                             **{f"p_dla_above_{c}": [sum(row[2] > c for row in d) for d in dla] for c in cuts}},
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("files", "runs")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
