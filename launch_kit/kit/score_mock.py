"""Score a mock run against truth with the legacy scorer's own matcher and cuts.

    bin/desi_py.sh kit/score_mock.py --mock KEY --run DIR [--reference DIR [--reference-catalogues DIR]] --out DIR

Runs under the pinned DESI stack, like the legacy downstream job. DIR of --run is a kit/run_mock.py
output: dlacat-*.fits and processed/processed-spectra-16-*.h5. --reference is the CPU production's
directory of processed files (its slice catalogues are looked for there, or in
--reference-catalogues); it is first cut down to the run's sightlines (OUT/reference-view), so the
two codes are scored on identical sightlines and truth.

Nothing about scoring is decided here. The matcher, the cuts and the definitions of purity and
completeness are imported from the legacy scorer (examples/molly_faithful_pc_plots.py of the pinned
mirror, MOCK_MIRROR), and its command line is also run unchanged on each catalogue
(OUT/legacy/<name>/nhi<floor>/), with the legacy production's operating point: SNR > 2,
P_DLA > 0.99, DLAFLAG == 0, Lyman-beta veto, BAL sightlines excluded, truth restricted to the
processed sightlines. The headline numbers computed here are checked against the ones it writes.

What this adds, on the same matched rows, for each column-density floor (20.0, 20.3) and each
rest-frame window (Lya only, Lya + Lyb), in OUT/score.json:
  purity, completeness   with a delete-one-file jackknife error (files are healpix pixels), and the
                         run-minus-reference difference with the jackknife error of the difference
  multiplicity           sightlines by number of truth absorbers and number of selected absorbers
                         (0, 1, 2, 3+); truth pairs on one sightline by velocity separation and
                         how many have both members recovered
  recovery               selected true positives: log N_HI minus truth and velocity offset from
                         truth (median, 16th to 84th percentiles, outlier fractions), in bins of
                         true column density and of SNR
and, for run against reference, the per-sightline P_DLA differences.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import run_mock  # same directory: pins

SNR_MIN, GP_CONF, DZ_REL, LYB_DZ = 2.0, 0.99, 0.01, 0.005  # the legacy production's operating point
Z_QSO_RANGE, LAM_RF_MAX = (2.0, 4.25), 1216.0
WINDOWS = {"lya_only": 1025.0, "lya_lyb": 911.0}
C_KMS = 299792.458


def percentiles(values):
    values = np.asarray(values, float)
    if not values.size:
        return {"n": 0}
    p16, p50, p84 = np.percentile(values, (16, 50, 84))
    return {"n": int(values.size), "median": float(p50), "p16": float(p16), "p84": float(p84)}


def jackknife(numerator, denominator, group, n_groups):
    """A ratio of counts, its delete-one-group values and their jackknife error."""
    top = np.bincount(group[numerator], minlength=n_groups).astype(float)
    bottom = np.bincount(group[denominator], minlength=n_groups).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        value = top.sum() / bottom.sum()
        deleted = (top.sum() - top) / (bottom.sum() - bottom)
    return value, deleted


def jackknife_error(deleted):
    n = len(deleted)
    return float(np.sqrt((n - 1) / n * np.sum((deleted - deleted.mean()) ** 2)))


def reference_view(run, reference, catalogues, out):
    """The reference's processed files and catalogue rows for the run's sightlines only."""
    import fitsio
    import h5py

    view = out / "reference-view"
    (view / "processed").mkdir(parents=True, exist_ok=True)
    ids = []
    for path in sorted((run / "processed").glob("processed-spectra-16-*.h5")):
        link = view / "processed" / path.name
        if not link.is_symlink():
            link.symlink_to(reference / path.name)
        with h5py.File(path, "r") as ours, h5py.File(link, "r") as theirs:
            if not np.array_equal(ours["target_ids"][()], theirs["target_ids"][()]):
                raise SystemExit(f"{path.name}: run and reference hold different targets")
            ids.append(ours["target_ids"][()])
    ids = np.concatenate(ids)
    slices = sorted(p for p in catalogues.glob("dlacat-*-mockcat-*-*.fits"))
    rows = [fitsio.read(str(p), ext=1) for p in slices]
    rows = np.concatenate([r[np.isin(r["TARGETID"], ids)] for r in rows])
    fitsio.write(str(view / "dlacat-reference-view.fits"), rows, extname="DLACAT", clobber=True)
    return view


def score(scorer, flag_lybeta, catalog_dir, mockdir, truth_path, bal_ids, file_of, n_files, nhi_min):
    """Every table for one catalogue at one column-density floor; arrays kept for pairing."""
    cat = scorer.load_catalog_dir(str(catalog_dir))
    cat["S2N_RED"] = np.asarray(cat["SNR_REDSIDE"], dtype=float)
    lookup = scorer.build_per_qso_snr(str(catalog_dir), mockdir=str(mockdir), restrict_to_processed=True)
    truth = scorer.load_truth_molly(str(truth_path), nhi_min, lookup, str(mockdir / "zcat.fits"))
    _, cat["NHI_TRUE"], cat["Z_TRUE"], _ = scorer.match_truth_to_cat_molly(cat, truth, DZ_REL)
    cat = flag_lybeta(cat, dz_match=LYB_DZ, targetid_col="TARGETID", z_col="Z_DLA", nhi_col="NHI")
    # sightlines inside the legacy sightline cuts, for the multiplicity table
    sightlines = np.array([t for t, (snr, z) in lookup.items()
                           if snr > SNR_MIN and Z_QSO_RANGE[0] < z < Z_QSO_RANGE[1] and t not in bal_ids])
    cells = {}
    for window, lam_rf_min in WINDOWS.items():
        cut = scorer.make_lambda_z_BAL_cuts(cat, lam_rf_min, LAM_RF_MAX, *Z_QSO_RANGE, bal_tids=bal_ids,
                                            z_col_for_min="Z_DLA", use_truth_z=True)
        truth_cut = scorer.make_lambda_z_BAL_cuts(truth, lam_rf_min, LAM_RF_MAX, *Z_QSO_RANGE, bal_tids=bal_ids,
                                                  z_col_for_min="Z_DLA", use_truth_z=False)
        tp = ~np.isnan(np.asarray(cut["NHI_TRUE"], float))
        good = (np.asarray(cut["DLAFLAG"], int) == 0) & ~np.asarray(cut["LYBETA_FLAG"], bool)
        _, _, purity = scorer.purity_min(cut, tp, SNR_MIN, nhi_min, GP_CONF, good)
        _, _, completeness = scorer.completeness_min(cut, tp, SNR_MIN, nhi_min, nhi_min, GP_CONF, truth_cut, good)
        # the same selection as purity_min / completeness_min, kept as masks for everything below
        selected = ((np.asarray(cut["S2N_RED"], float) > SNR_MIN) & (np.asarray(cut["NHI"], float) > nhi_min)
                    & (np.asarray(cut["P_DLA"], float) > GP_CONF) & good)
        truth_kept = (np.asarray(truth_cut["S2N_RED"], float) > SNR_MIN) & (np.asarray(truth_cut["NHI"], float) > nhi_min)
        cat_ids, truth_ids = np.asarray(cut["TARGETID"], np.int64), np.asarray(truth_cut["TARGETID"], np.int64)
        cat_file = np.array([file_of[int(t)] for t in cat_ids], int)
        truth_file = np.array([file_of[int(t)] for t in truth_ids], int)
        p_value, p_deleted = jackknife(selected & tp, selected, cat_file, n_files)
        top = np.bincount(cat_file[selected & tp], minlength=n_files).astype(float)
        bottom = np.bincount(truth_file[truth_kept], minlength=n_files).astype(float)
        c_value, c_deleted = top.sum() / bottom.sum(), (top.sum() - top) / (bottom.sum() - bottom)
        if not (np.isclose(p_value, purity, equal_nan=True) and np.isclose(c_value, completeness, equal_nan=True)):
            raise SystemExit("the masks here do not reproduce the legacy purity and completeness")

        # multiplicity: truth absorbers against selected absorbers per sightline
        n_truth = dict(zip(*np.unique(truth_ids[truth_kept], return_counts=True)))
        n_found = dict(zip(*np.unique(cat_ids[selected], return_counts=True)))
        confusion = np.zeros((4, 4), int)
        for t in sightlines:
            confusion[min(n_truth.get(t, 0), 3), min(n_found.get(t, 0), 3)] += 1
        recovered = {(int(t), float(z), float(n)) for t, z, n in
                     zip(cat_ids[selected & tp], np.asarray(cut["Z_TRUE"], float)[selected & tp],
                         np.asarray(cut["NHI_TRUE"], float)[selected & tp])}
        truth_z, truth_nhi = np.asarray(truth_cut["Z_DLA"], float), np.asarray(truth_cut["NHI"], float)
        pairs = {"below_3000": [0, 0], "3000_to_10000": [0, 0], "above_10000": [0, 0]}
        for t in (t for t, n in n_truth.items() if n >= 2):
            rows = np.flatnonzero((truth_ids == t) & truth_kept)
            rows = rows[np.argsort(truth_z[rows])]
            for a, b in zip(rows[:-1], rows[1:]):
                dv = C_KMS * (truth_z[b] - truth_z[a]) / (1 + 0.5 * (truth_z[a] + truth_z[b]))
                key = "below_3000" if dv < 3000 else "3000_to_10000" if dv < 10000 else "above_10000"
                pairs[key][0] += 1
                pairs[key][1] += all((int(t), float(truth_z[i]), float(truth_nhi[i])) in recovered for i in (a, b))

        # recovery of the selected true positives
        hit = selected & tp
        true_nhi, snr = np.asarray(cut["NHI_TRUE"], float)[hit], np.asarray(cut["S2N_RED"], float)[hit]
        d_nhi = np.asarray(cut["NHI"], float)[hit] - true_nhi
        true_z = np.asarray(cut["Z_TRUE"], float)[hit]
        d_v = C_KMS * (np.asarray(cut["Z_DLA"], float)[hit] - true_z) / (1 + true_z)

        def recovery(mask):
            return {"log_nhi_minus_truth": {**percentiles(d_nhi[mask]),
                                            "beyond_0.5_dex": float(np.mean(np.abs(d_nhi[mask]) > 0.5)) if mask.any() else None},
                    "velocity_offset_kms": {**percentiles(d_v[mask]),
                                            "beyond_1000": float(np.mean(np.abs(d_v[mask]) > 1000)) if mask.any() else None}}

        nhi_edges, snr_edges = (nhi_min, 20.7, 21.2, np.inf), (SNR_MIN, 4.0, 8.0, np.inf)
        cells[window] = {
            "n_selected": int(selected.sum()), "n_true_positive": int((selected & tp).sum()),
            "n_truth": int(truth_kept.sum()), "n_sightlines": int(len(sightlines)),
            "purity": float(p_value), "purity_jackknife_error": jackknife_error(p_deleted),
            "completeness": float(c_value), "completeness_jackknife_error": jackknife_error(c_deleted),
            "multiplicity_truth_rows_by_selected_columns_0_1_2_3plus": confusion.tolist(),
            "truth_pairs_total_and_both_recovered": pairs,
            "recovery": {"all": recovery(np.ones(len(d_nhi), bool)),
                         "by_true_log_nhi": {f"{lo:g}_to_{hi:g}": recovery((true_nhi >= lo) & (true_nhi < hi))
                                             for lo, hi in zip(nhi_edges[:-1], nhi_edges[1:])},
                         "by_snr": {f"{lo:g}_to_{hi:g}": recovery((snr >= lo) & (snr < hi))
                                    for lo, hi in zip(snr_edges[:-1], snr_edges[1:])}},
            "_deleted": {"purity": p_deleted, "completeness": c_deleted},
        }
    return cells


def legacy_headline(directory):
    """(purity, completeness) per window as the unchanged legacy command wrote them."""
    values = {}
    for line in (directory / "molly_summary_combined.tsv").read_text().splitlines()[1:]:
        window, _, _, _, _, purity, completeness, _ = line.split("\t")
        values[window] = (float(purity), float(completeness))
    return values


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", required=True, metavar="KEY")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--reference", type=Path, help="the CPU production's directory of processed files")
    ap.add_argument("--reference-catalogues", type=Path, help="where its slice catalogues are (default: --reference)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    import fitsio
    import h5py

    p = run_mock.pins()
    mockdir, source = Path(p[f"MOCK_{args.mock}_DIR"]), Path(p["MOCK_MIRROR"]) / "source"
    truth_path, bal_path = mockdir / p["MOCK_TRUTH_NAME"], mockdir / "bal_cat.fits"
    sys.dont_write_bytecode = True  # the mirror is a read-only reference
    sys.path[:0] = [str(source), str(source / "examples")]
    import molly_faithful_pc_plots as scorer
    from gpy_dla_detection.postprocess.lyb_veto import flag_lybeta

    args.out.mkdir(parents=True, exist_ok=True)
    catalogues = {"run": args.run}
    if args.reference:
        catalogues["reference"] = reference_view(args.run, args.reference,
                                                 args.reference_catalogues or args.reference, args.out)
    file_of, p_dla = {}, {name: [] for name in catalogues}
    names = sorted(path.name for path in (args.run / "processed").glob("processed-spectra-16-*.h5"))
    for k, name in enumerate(names):
        for label, directory in catalogues.items():
            with h5py.File(directory / "processed" / name, "r") as h5:
                p_dla[label].append(h5["p_dlas"][()])
                file_of.update((int(t), k) for t in h5["target_ids"][()])
    bal_ids = set(int(t) for t in fitsio.read(str(bal_path), ext=1, columns=["TARGETID"])["TARGETID"])

    report = {"tool": "kit/score_mock.py", "mock": args.mock, "files": len(names), "sightlines": len(file_of),
              "operating_point": {"snr_min": SNR_MIN, "p_dla_min": GP_CONF, "dz_rel": DZ_REL, "lyb_veto_dz": LYB_DZ,
                                  "z_qso": Z_QSO_RANGE, "bal_excluded": True, "truth_scope": "processed sightlines"},
              "legacy_scorer": str(Path("examples") / "molly_faithful_pc_plots.py"), "mirror_sha": p["MOCK_SCIENCE_SHA"],
              "cells": {}}
    for nhi_min in (20.0, 20.3):
        cell = {}
        for label, directory in catalogues.items():
            legacy_out = args.out / "legacy" / label / f"nhi{nhi_min}"
            subprocess.run([sys.executable, "-B", str(source / "examples" / "molly_faithful_pc_plots.py"),
                            "--catalog-dir", str(directory), "--truth", str(truth_path), "--bal-cat", str(bal_path),
                            "--no-bal", "--mockdir", str(mockdir), "--snr-min", str(SNR_MIN), "--nhi-min", str(nhi_min),
                            "--truth-nhi-min", str(nhi_min), "--gp-conf", str(GP_CONF), "--lyb-veto",
                            "--restrict-truth-to-processed", "--out", str(legacy_out)],
                           check=True, stdout=(args.out / f"legacy-{label}-nhi{nhi_min}.log").open("w"),
                           stderr=subprocess.STDOUT)
            cell[label] = score(scorer, flag_lybeta, directory, mockdir, truth_path, bal_ids, file_of, len(names), nhi_min)
            for window, (purity, completeness) in legacy_headline(legacy_out).items():
                ours = cell[label][window]
                if abs(ours["purity"] - purity) > 5e-5 or abs(ours["completeness"] - completeness) > 5e-5:
                    raise SystemExit(f"{label} nhi{nhi_min} {window}: headline differs from the legacy command")
        if "reference" in cell:
            cell["run_minus_reference"] = {}
            for window in WINDOWS:
                a, b = cell["run"][window], cell["reference"][window]
                cell["run_minus_reference"][window] = {
                    q: {"difference": a[q] - b[q], "jackknife_error": jackknife_error(a["_deleted"][q] - b["_deleted"][q])}
                    for q in ("purity", "completeness")}
        for label in catalogues:
            for window in WINDOWS:
                del cell[label][window]["_deleted"]
        report["cells"][f"log_nhi_{nhi_min}"] = cell
    if "reference" in catalogues:
        a, b = np.concatenate(p_dla["run"]), np.concatenate(p_dla["reference"])
        delta = np.abs(a - b)
        report["p_dla_run_against_reference"] = {
            "max_abs_difference": float(np.nanmax(delta)), "n_above_1e-6": int(np.sum(delta > 1e-6)),
            "n_above_0.01": int(np.sum(delta > 0.01)),
            "decisions_changed_at": {str(c): int(np.sum((a > c) != (b > c))) for c in (0.5, 0.9, 0.99)}}
    (args.out / "score.json").write_text(json.dumps(report, indent=1) + "\n")
    for key, cell in report["cells"].items():
        for label in catalogues:
            for window in WINDOWS:
                c = cell[label][window]
                print(f"{key} {window:8s} {label:9s} purity {c['purity']:.4f} +- {c['purity_jackknife_error']:.4f}  "
                      f"completeness {c['completeness']:.4f} +- {c['completeness_jackknife_error']:.4f}  "
                      f"(selected {c['n_selected']}, truth {c['n_truth']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
