"""Compare two runs of the same mock sightlines: stage M1's controlled parity, file by file.

    python -B kit/compare_mock_runs.py --a DIR --b DIR --out FILE.json [--b-legacy] [--label TEXT]

A and B each hold processed/processed-spectra-16-<hp>.h5 and dlacat-*-mockcat-<p>-<q>.fits (the
layout kit/run_mock.py writes; the CPU mock production has the same names). Every processed file
of A is compared with the file of the same name in B.

Two different statements, chosen by --b-legacy:

  same code, same stream (default)   A and B are Finder runs that differ in backend only (scalar,
      CUDA, Voigt backend). Every rung is deterministic given the seed, so everything is gated at
      the Finder's frozen tolerances (parity/likelihood_tolerances.py): log evidence of every rung,
      model posteriors, which rungs were evaluated, the selected model, and the catalogue rows.
  Finder against the CPU production (--b-legacy)   B drew its M2 to M4 partners from an unseeded
      stream, so only the null and one-absorber rungs are comparable number for number and only
      those are gated; sightlines that stop there must also select the same model. The higher
      rungs are reported as differences, not judged: kit/replay_mock.py is their controlled test.
      Rungs the Finder did not evaluate carry posterior 0 where the legacy file has NaN; both are
      read as "not evaluated".
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import run_mock  # same directory: pins


def tolerances(checkout):
    """The Finder's frozen acceptance limits, read from the checkout the kit pins."""
    scope = {}
    exec((Path(checkout) / "parity/likelihood_tolerances.py").read_text(), scope)
    return {k: scope[k] for k in ("LOG_EVIDENCE_ATOL", "POSTERIOR_ATOL", "POSTERIOR_RTOL", "CATALOGUE_ATOL")}


def ladder(h5):
    """(log evidences, posteriors) as (n, rungs) arrays; a rung that was not evaluated is NaN in both."""
    evidences = np.column_stack((h5["log_likelihoods_no_dla"][()], h5["log_likelihoods_dla"][()]))
    posteriors = np.where(np.isfinite(evidences), h5["model_posteriors"][()], np.nan)
    return evidences, posteriors


def catalogue_rows(directory, targetids):
    """{TARGETID: sorted (Z_DLA, NHI, P_DLA) rows} from every slice catalogue in a directory."""
    from astropy.io import fits

    wanted, rows = set(int(t) for t in targetids), {}
    for path in sorted(Path(directory).glob("dlacat-*-mockcat-*.fits")):
        if not re.search(r"mockcat-\d+-\d+\.fits$", path.name):
            continue
        table = fits.getdata(path, 1)
        for tid, z, nhi, p in zip(table["TARGETID"], table["Z_DLA"], table["NHI"], table["P_DLA"]):
            if int(tid) in wanted:
                rows.setdefault(int(tid), []).append((float(z), float(nhi), float(p)))
    return {tid: sorted(r) for tid, r in rows.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--a-catalogues", type=Path, help="directory of A's slice catalogues (default: A)")
    ap.add_argument("--b-catalogues", type=Path, help="directory of B's slice catalogues (default: B)")
    ap.add_argument("--b-legacy", action="store_true", help="B is the CPU production: gate the deterministic rungs only")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    import h5py

    tol = tolerances(run_mock.pins()["FINDER_CHECKOUT"])
    files, totals = [], {"sightlines": 0, "status_differs": 0, "rungs_evaluated_differ": 0, "selected_differs": 0,
                         "rows_differ": 0, "rows_compared": 0}
    worst_evidence = np.zeros(5)
    worst_posterior = worst_row = 0.0
    posterior_fail = 0
    a_processed = args.a / "processed" if (args.a / "processed").is_dir() else args.a
    b_processed = args.b / "processed" if (args.b / "processed").is_dir() else args.b
    for path in sorted(a_processed.glob("processed-spectra-16-*.h5")):
        with h5py.File(path, "r") as a, h5py.File(b_processed / path.name, "r") as b:
            ids = a["target_ids"][()]
            if not np.array_equal(ids, b["target_ids"][()]):
                raise SystemExit(f"{path.name}: the two runs hold different targets or orders")
            ea, pa = ladder(a)
            eb, pb = ladder(b)
            status_differs = int(np.sum(a["status"][()] != b["status"][()])) if "status" in b else 0
        depth = ea.shape[1] if not args.b_legacy else 2  # gated rungs
        with np.errstate(invalid="ignore"):
            de, dp = np.abs(ea - eb), np.abs(pa - pb)
            selected_a, selected_b = np.nanargmax(np.nan_to_num(pa, nan=-1), 1), np.nanargmax(np.nan_to_num(pb, nan=-1), 1)
        worst_evidence = np.fmax(worst_evidence, np.nan_to_num(np.nanmax(np.where(np.isfinite(de), de, 0), 0)))
        # judged: every sightline (same stream), or those where both runs stop at one absorber (legacy)
        judged = np.ones(len(ids), bool) if not args.b_legacy else (
            ~np.isfinite(ea[:, 2:]).any(1) & ~np.isfinite(eb[:, 2:]).any(1))
        gate = dp[judged][:, :depth] if not args.b_legacy else dp[judged]
        ref = np.abs(pb[judged][:, : gate.shape[1]])
        finite = np.isfinite(gate)
        worst_posterior = max(worst_posterior, float(gate[finite].max()) if finite.any() else 0.0)
        posterior_fail += int(np.sum(gate[finite] > tol["POSTERIOR_ATOL"] + tol["POSTERIOR_RTOL"] * ref[finite]))
        rungs_differ = int(np.sum((np.isfinite(ea) != np.isfinite(eb))[:, :depth].any(1)))
        selected_differs = int(np.sum(selected_a[judged] != selected_b[judged]))
        rows_a = catalogue_rows(args.a_catalogues or args.a, ids[judged])
        rows_b = catalogue_rows(args.b_catalogues or args.b, ids[judged])
        rows_differ = 0
        for tid in ids[judged]:
            ra, rb = rows_a.get(int(tid), []), rows_b.get(int(tid), [])
            if len(ra) != len(rb):
                rows_differ += 1
                continue
            if ra:
                delta = float(np.max(np.abs(np.array(ra) - np.array(rb))))
                worst_row = max(worst_row, delta)
                rows_differ += delta > tol["CATALOGUE_ATOL"]
        files.append({"file": path.name, "sightlines": int(len(ids)), "judged": int(judged.sum()),
                      "status_differs": status_differs, "rungs_evaluated_differ": rungs_differ,
                      "selected_differs": selected_differs, "rows_differ": int(rows_differ),
                      "max_abs_delta_log_evidence_by_rung": np.nan_to_num(np.nanmax(np.where(np.isfinite(de), de, 0), 0)).tolist()})
        totals["sightlines"] += int(len(ids))
        totals["rows_compared"] += int(judged.sum())
        for key, value in (("status_differs", status_differs), ("rungs_evaluated_differ", rungs_differ),
                           ("selected_differs", selected_differs), ("rows_differ", int(rows_differ))):
            totals[key] += value
    gated = worst_evidence[: (2 if args.b_legacy else 5)]
    passed = bool(files and gated.max() <= tol["LOG_EVIDENCE_ATOL"] and posterior_fail == 0
                  and not any(totals[k] for k in ("status_differs", "rungs_evaluated_differ", "selected_differs", "rows_differ")))
    report = {
        "tool": "kit/compare_mock_runs.py", "label": args.label, "a": str(args.a), "b": str(args.b),
        "statement": "Finder against the CPU production, deterministic rungs gated" if args.b_legacy
                     else "same code and stream, every rung gated",
        "tolerances": tol, "passed": passed, **totals,
        "max_abs_delta_log_evidence_by_rung": worst_evidence.tolist(),
        "gated_rungs": int(len(gated)), "max_abs_delta_posterior_judged": worst_posterior,
        "posterior_outside_tolerance": posterior_fail, "max_abs_delta_catalogue_row_judged": worst_row,
        "files": files,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
