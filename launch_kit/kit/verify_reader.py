"""Verify the kit DESI reader against the production I/O layer, and the Finder's ingestion of it.

    python -B kit/verify_reader.py --position P [--selection]      # runtime venv (gp_dla_finder importable)
    python -B kit/verify_reader.py --mock KEY --position I         # mock layout: inputs under mock-KEY/

Inputs (under READER_VALIDATION_ROOT): oracle-P/oracle.npz (kit/desi_reader_oracle.py: arrays the
production code handed to inference), reader-P/reader.npz (kit/desi_reader.py), and the Nevis
production outputs (processed-main-dark-P.h5, SELECTED_TARGETS.tsv). Checks, all bitwise:
  A  reader vs oracle      target set and order, z, wavelength grid (dtype and values, strictly
                           increasing), flux, pixel mask, noise variance (NaN where ivar == 0),
                           skipped targets, catalogue SNRs;
  B  Finder ingestion      Spectrum(wave, flux, ivar, z, mask) built from the reader gives the oracle's
                           wavelength, mask and noise variance (Spectrum.noise_variance), bit for bit;
  C  vs production run     the oracle's SNR_REDSIDE / SNR_FOREST and z equal the values the Nevis
                           production run stored for the same targets (so today's DESI stack and
                           inputs reproduce what production read);
  S  selection (--selection) the reader's full selection equals production's SELECTED_TARGETS.tsv
                           row for row (TARGETID, Z, position).
With --mock KEY, check C reads the CPU mock production's processed-spectra-16-<hp>.h5 under
MOCK_<KEY>_CPU_PROCESSED, and additionally requires the production file to hold exactly the oracle's
targets in the oracle's order (the mock pipeline stores one row per selected spectrum of the file).
Writes verify-P.json beside the inputs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1]


def pins():
    out = {}
    for line in (KIT / "pins.env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip().strip('"')
    return out


def same(a, b):
    """Bitwise equality including dtype, shape and NaN positions."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--position", type=int, required=True)
    ap.add_argument("--mock", metavar="KEY")
    ap.add_argument("--selection", action="store_true")
    args = ap.parse_args(argv)
    p = pins()
    root = Path(p["READER_VALIDATION_ROOT"])
    if args.mock:
        if args.selection:
            raise SystemExit("--selection is for the Nevis layout")
        root = root / f"mock-{args.mock}"
    o = dict(np.load(root / f"oracle-{args.position}" / "oracle.npz"))
    r = dict(np.load(root / f"reader-{args.position}" / "reader.npz"))
    checks = []

    def add(group, name, ok, detail=""):
        checks.append({"group": group, "check": name, "ok": bool(ok), "detail": detail})

    # A. reader vs oracle
    add("A", "same targets passed to inference, same order", same(r["targetid"], o["targetid"]), f"{len(o['targetid'])} targets")
    add("A", "same skipped targets", set(r["selected_targetid"][r["status"] != "ok"].tolist()) == set(o["skipped_targetid"].tolist()),
        f"skipped {o['skipped_targetid'].tolist()}")
    add("A", "same selection for the position", same(r["selected_targetid"], o["selected_targetid"]) and same(r["selected_z"], o["selected_z"]))
    add("A", "z bitwise", same(r["z_qso"], o["z_qso"]))
    add("A", "wavelength grid bitwise", same(r["wave"], o["wave"]), f"{o['wave'].dtype}, {o['wave'].size} pixels")
    add("A", "wavelength strictly increasing", np.all(np.diff(o["wave"]) > 0), f"{o['wave'][0]:.4f}..{o['wave'][-1]:.4f} A")
    add("A", "flux bitwise", same(r["flux"], o["flux"]), str(o["flux"].dtype))
    add("A", "pixel mask bitwise", same(r["pixel_mask"], o["pixel_mask"]), f"{int(o['pixel_mask'].sum())} masked pixels")
    add("A", "noise variance bitwise (reference arithmetic)", same(r["noise_variance_ref"], o["noise_variance"]))
    add("A", "SNR_REDSIDE bitwise", same(r["snr_redside"], o["snr_redside"]))
    add("A", "SNR_FOREST bitwise", same(r["snr_forest"], o["snr_forest"]))
    add("A", "no duplicate TARGETID in the coadd", int(r["n_matches"].max()) <= 1, f"max matches {int(r['n_matches'].max())}")

    # B. Finder ingestion
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(p["FINDER_CHECKOUT"]) / "src"))
    from gp_dla_finder.gp.spectrum import Spectrum
    w_ok = m_ok = nv_ok = True
    for i in range(len(r["targetid"])):
        s = Spectrum(r["wave"], r["flux"][i], r["ivar"][i], float(r["z_qso"][i]), r["pixel_mask"][i])
        w_ok &= same(np.asarray(s.wavelength), o["wave"])
        m_ok &= same(np.asarray(s.mask), o["pixel_mask"][i])
        nv_ok &= same(s.noise_variance, o["noise_variance"][i])
    add("B", "Finder Spectrum wavelength == production", w_ok)
    add("B", "Finder Spectrum mask == production pixel_mask", m_ok)
    add("B", "Finder Spectrum.noise_variance == production noise_variance", nv_ok)

    # C. vs the production run (Nevis, or the CPU mock production)
    import h5py
    if args.mock:
        # the oracle records the spectra file it read: .../spectra-16-<hp>.fits
        spectra_file = json.loads((root / f"oracle-{args.position}" / "oracle.json").read_text())["coadd"]["path"]
        prod = Path(p[f"MOCK_{args.mock}_CPU_PROCESSED"]) / f"processed-{Path(spectra_file).stem}.h5"
    else:
        prod = Path(p["NEVIS_PRODUCTION_PROVENANCE"]).parent / "processed" / f"processed-main-dark-{args.position}.h5"
    if prod.is_file():
        with h5py.File(prod, "r") as h:
            tids, snr, snrb, zq = h["target_ids"][()], h["snrs"][()], h["snrs_blue"][()], h["z_qsos"][()]
        idx = {int(t): k for k, t in enumerate(tids)}
        rows = [idx.get(int(t)) for t in o["targetid"]]
        found = all(k is not None for k in rows)
        add("C", "every oracle target present in the production output", found, prod.name)
        if args.mock:
            add("C", "production file holds exactly the oracle's targets, in order",
                same(np.asarray(tids, dtype=np.int64), o["targetid"]), f"{len(tids)} rows")
        if found:
            add("C", "SNR_REDSIDE equals production (bitwise)", same(snr[rows], o["snr_redside"]))
            add("C", "SNR_FOREST equals production (bitwise)", same(snrb[rows], o["snr_forest"]))
            add("C", "z equals production (bitwise)", same(zq[rows].astype(np.float64), o["z_qso"]))
    else:
        add("C", "production output present", False, str(prod))

    # S. full selection vs production
    if args.selection:
        sel = dict(np.load(root / "selection.npz"))
        tsv = Path(p["NEVIS_PRODUCTION_PROVENANCE"]) / "SELECTED_TARGETS.tsv"
        pos, tid, z = [], [], []
        with tsv.open() as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                _, a, b, c = line.rstrip("\n").split("\t")
                pos.append(int(a)); tid.append(int(b))
                z.append(float(c[len("np.float64("):-1]) if c.startswith("np.float64(") else float(c))
        pos, tid, z = np.array(pos), np.array(tid, dtype=np.int64), np.array(z)
        # production lists targets in finder order (position by position); compare as sets of rows
        a = np.rec.fromarrays([sel["targetid"], sel["z"], sel["position"]])
        b = np.rec.fromarrays([tid, z, pos])
        add("S", "selection size equals production", len(a) == len(b) == int(p["NEVIS_N_SELECTED"]), f"{len(a)} vs {len(b)}")
        ka = np.sort(a, order=["f0"]); kb = np.sort(b, order=["f0"])
        add("S", "same TARGETIDs", np.array_equal(ka["f0"], kb["f0"]))
        add("S", "same Z per TARGETID (bitwise)", np.array_equal(ka["f1"].view(np.uint64), kb["f1"].view(np.uint64)))
        add("S", "same position per TARGETID", np.array_equal(ka["f2"], kb["f2"]))
        # within a position, production keeps catalogue order
        order_ok = True
        for q in np.unique(pos)[:50]:
            order_ok &= np.array_equal(sel["targetid"][sel["position"] == q], tid[pos == q])
        add("S", "catalogue order within positions (first 50 positions)", order_ok)

    passed = all(c["ok"] for c in checks)
    out = root / f"verify-{args.position}.json"
    out.write_text(json.dumps({"position": args.position, "passed": passed, "checks": checks}, indent=2) + "\n")
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'}  [{c['group']}] {c['check']}  {c['detail']}")
    print(f"{'READER VERIFIED' if passed else 'READER NOT VERIFIED'} for position {args.position}: "
          f"{sum(c['ok'] for c in checks)}/{len(checks)}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
