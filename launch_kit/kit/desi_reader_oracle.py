"""Capture the arrays the production I/O layer handed to inference: the reader's oracle.

    bin/desi_py.sh kit/desi_reader_oracle.py --position P [--max-targets N] --out DIR     # Nevis
    bin/desi_py.sh kit/desi_reader_oracle.py --mock KEY --position I --out DIR            # mock (see below)

Runs the production code itself, from the read-only checksummed mirror of science commit 0407d33
(the code Nevis production ran), under the pinned DESI stack:
  * desi-DLAGP.read_catalog(qsocat, balmask=False, bytile=False) and _hpx_group(catalog, 16) select
    and group the targets exactly as production did;
  * dlasearch.dlasearch_hpx builds the coadd path and calls process_spectra_group, which reads the
    coadd (desispec read_spectra + coadd_cameras), associates targets, builds masks and noise
    variance, applies the search-window rule and computes the catalogue SNRs.
Only inference is replaced. run_bayes_select and gpy_dla_detection are never imported: stand-ins are
put in sys.modules, and DLAHolder(...) returns a Recorder that keeps a copy of every array passed to
process_qso and leaves every result NaN (so no absorber rows are built and nothing is written except
an empty 'processed' directory under --out). Mirror files are checked against the mirror's
SHA256SUMS, and that file against the pin, before anything is imported.

With --mock KEY the production code is the mock pipeline's (science 891db99, MOCK_MIRROR):
desi-DLAGP.read_mock_catalog selects, the spectra-16 file list is built and sorted with the statements
of desi-DLAGP.main (which has no callable for it; they are repeated here, and the kit reader's own
listing is checked against this one), and dlasearch.dlasearch_mock restricts the catalogue to the file's
fibermap and calls process_spectra_group. --position is the index into that list, as in production.

Writes DIR/oracle.npz (arrays) and DIR/oracle.json (provenance and counts).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1]
MIRROR_FILES = ("source/desi-DLAGP.py", "source/dlasearch.py", "source/constants.py", "source/fitwarning.py")


def pins():
    out = {}
    for line in (KIT / "pins.env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip().strip('"')
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_mirror(mirror, sums_pin):
    sums = mirror / "SHA256SUMS"
    if sha256(sums) != sums_pin:
        raise SystemExit("mirror SHA256SUMS differs from its pin")
    listed = dict(reversed(line.split("  ", 1)) for line in sums.read_text().splitlines() if line.strip())
    out = {}
    for rel in MIRROR_FILES:
        digest = sha256(mirror / rel)
        if listed.get(rel) != digest:
            raise SystemExit(f"{rel}: sha256 differs from the mirror manifest")
        out[rel] = digest
    return out


class Recorder:
    """Stands in for DLAHolder inside process_spectra_group."""

    def __init__(self, max_dlas, single_absorber_model, figure_dir):
        self.max_dlas = max_dlas
        self.single_absorber_model = single_absorber_model
        self.figure_dir = figure_dir
        self.calls = []
        self.saved = []

    def initialize_results(self, num_spectra):
        n, k = num_spectra, self.max_dlas
        nan = lambda *shape: np.full(shape, np.nan)
        self.results = {
            "log_posteriors_no_dla": nan(n), "p_no_dlas": nan(n),
            "MAP_z_dlas": nan(n, k), "z_dla_errs": nan(n, k), "MAP_log_nhis": nan(n, k), "log_nhi_errs": nan(n, k),
            "log_posteriors_dla": nan(n, k), "p_dlas": nan(n), "model_posteriors": nan(n, 2 + k),
            "snrs": nan(n), "snrs_blue": nan(n), "detection_flags": np.zeros(n, dtype=bool),
        }

    def process_qso(self, entry, tid, wavelengths, flux, noise_variance, pixel_mask, z_qso):
        self.calls.append({
            "entry": int(entry), "targetid": int(tid), "z_qso": z_qso,
            "wavelengths": np.array(wavelengths, copy=True), "flux": np.array(flux, copy=True),
            "noise_variance": np.array(noise_variance, copy=True), "pixel_mask": np.array(pixel_mask, copy=True),
        })

    def save_results(self, output_file):
        self.saved.append(str(output_file))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--position", type=int, required=True,
                    help="Nevis: NESTED nside-16 pixel (HPXPIXEL // 16); mock: index into the sorted file list")
    ap.add_argument("--mock", metavar="KEY", help="use the mock pipeline on the mock pinned as MOCK_<KEY>_DIR")
    ap.add_argument("--max-targets", type=int, default=0, help="first N selected targets of the position (0 = all)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-catalog-hash", action="store_true")
    args = ap.parse_args(argv)
    p = pins()
    if args.mock:
        mockdir = p[f"MOCK_{args.mock}_DIR"]
        mirror, sums_pin, science = Path(p["MOCK_MIRROR"]), p["MOCK_MIRROR_SUMS_SHA256"], p["MOCK_SCIENCE_SHA"]
        qsocat, cat_pin = os.path.join(mockdir, p["MOCK_QSOCAT_NAME"]), p[f"MOCK_{args.mock}_QSOCAT_SHA256"]
    else:
        mirror, sums_pin, science = Path(p["NEVIS_MIRROR"]), p["NEVIS_MIRROR_SUMS_SHA256"], p["NEVIS_SCIENCE_SHA"]
        qsocat, cat_pin = p["NEVIS_QSO_CAT"], p["NEVIS_QSO_CAT_SHA256"]
    mirror_digests = verify_mirror(mirror, sums_pin)
    cat_sha = None
    if not args.skip_catalog_hash:
        cat_sha = sha256(qsocat)
        if cat_sha != cat_pin:
            raise SystemExit("QSO catalogue sha256 differs from its pin")
    args.out.mkdir(parents=True, exist_ok=False)

    holder = {}
    rbs = types.ModuleType("run_bayes_select")
    def DLAHolder(**kwargs):  # noqa: N802 - mirrors the production name
        holder["kwargs"] = sorted(kwargs)
        holder["recorder"] = Recorder(kwargs["max_dlas"], kwargs["single_absorber_model"], kwargs["figure_dir"])
        return holder["recorder"]
    rbs.DLAHolder = DLAHolder
    gpy = types.ModuleType("gpy_dla_detection")
    gpy.__path__ = []
    setp = types.ModuleType("gpy_dla_detection.set_parameters")
    setp.Parameters = lambda **kwargs: None
    sys.modules.update({"run_bayes_select": rbs, "gpy_dla_detection": gpy, "gpy_dla_detection.set_parameters": setp})
    sys.path.insert(0, str(mirror / "source"))
    import constants  # noqa: E402
    import dlasearch  # noqa: E402
    spec = importlib.util.spec_from_file_location("desi_dlagp", mirror / "source" / "desi-DLAGP.py")
    desi_dlagp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(desi_dlagp)

    if args.mock:
        catalog = desi_dlagp.read_mock_catalog(qsocat, False, mockdir)
        # desi-DLAGP.main, mock section: list, sort by integer pixel, index by position
        datapath = f"{mockdir}/spectra-16"
        speclist, all_level2 = [], []
        for level1 in os.listdir(f"{datapath}"):
            for level2 in os.listdir(f"{datapath}/{level1}"):
                if os.path.exists(f"{datapath}/{level1}/{level2}/spectra-16-{level2}.fits"):
                    speclist.append(f"{datapath}/{level1}/{level2}/spectra-16-{level2}.fits")
                    all_level2.append(level2)
        speclist = np.array(speclist)[np.argsort(list(map(int, all_level2)))]
        coadd = Path(str(speclist[args.position]))
        if args.max_targets:
            raise SystemExit("--max-targets is not available with --mock: dlasearch_mock selects the targets")
        import desispec.io
        hpxcat = catalog[np.isin(catalog["TARGETID"], desispec.io.read_fibermap(str(coadd))["TARGETID"])]
    else:
        catalog = desi_dlagp.read_catalog(qsocat, False, False)
        group = desi_dlagp._hpx_group(catalog, int(p["NEVIS_GROUP_NSIDE"]))
        hpxcat = catalog[group == args.position]
        if args.max_targets:
            hpxcat = hpxcat[: args.max_targets]
        coadd = Path(p["NEVIS_SPECTRA_ROOT"]) / str(args.position // 100) / str(args.position) / \
            f"coadd-{p['NEVIS_SURVEY']}-{p['NEVIS_PROGRAM']}-{args.position}.fits"
    model_params = {
        "params_dict": {}, "params_subdla_dict": {}, "learned_file": None, "catalog_name": None,
        "los_catalog": None, "dla_catalog": None, "dla_samples_file": None, "sub_dla_samples_file": None,
        "min_z_separation": 3000.0, "prev_tau_0": 0.00246, "prev_beta": 3.62, "max_dlas": 4,
        "plot_figures": False, "max_workers": 1, "batch_size": 1, "figure_dir": str(args.out / "oracle-work"),
        "filter_low_likelihood": True, "single_absorber_model": True,
    }
    if args.mock:
        # production passes the whole selected catalogue; dlasearch_mock restricts it to the file
        result = dlasearch.dlasearch_mock(str(coadd), catalog, model_params)
    else:
        result = dlasearch.dlasearch_hpx(args.position, p["NEVIS_SURVEY"], p["NEVIS_PROGRAM"],
                                         p["NEVIS_SPECTRA_ROOT"], hpxcat, model_params)
    rec = holder["recorder"]
    calls = rec.calls
    if not calls:
        raise SystemExit("process_qso was never called")
    wave = calls[0]["wavelengths"]
    same_wave = all(c["wavelengths"].dtype == wave.dtype and np.array_equal(c["wavelengths"], wave) for c in calls)
    entries = np.array([c["entry"] for c in calls])
    snrs = rec.results["snrs"][entries]
    snrs_blue = rec.results["snrs_blue"][entries]
    recorded = set(int(c["targetid"]) for c in calls)
    skipped = [int(t) for t in np.asarray(hpxcat["TARGETID"]) if int(t) not in recorded]
    np.savez(
        args.out / "oracle.npz",
        wave=wave,
        targetid=np.array([c["targetid"] for c in calls], dtype=np.int64),
        entry=entries,
        z_qso=np.array([c["z_qso"] for c in calls], dtype=np.float64),
        flux=np.stack([c["flux"] for c in calls]),
        noise_variance=np.stack([c["noise_variance"] for c in calls]),
        pixel_mask=np.stack([c["pixel_mask"] for c in calls]),
        snr_redside=snrs, snr_forest=snrs_blue,
        selected_targetid=np.asarray(hpxcat["TARGETID"], dtype=np.int64),
        selected_z=np.asarray(hpxcat["Z"], dtype=np.float64),
        skipped_targetid=np.array(skipped, dtype=np.int64),
    )
    import desispec
    info = {
        "tool": "kit/desi_reader_oracle.py", "layout": f"mock {args.mock}" if args.mock else "nevis",
        "position": args.position, "max_targets": args.max_targets,
        "reference_code": {"science_sha": science, "mirror": str(mirror), "files": mirror_digests},
        "desi_stack": {"env": f"{p['DESI_ENV_SCRIPT']} {p['DESI_ENV_VERSION']}", "python": sys.version.split()[0],
                       "numpy": np.__version__, "desispec": desispec.__version__, "desispec_path": desispec.__file__},
        "qso_catalog": {"path": qsocat, "sha256": cat_sha, "n_selected_total": int(len(catalog))},
        "coadd": {"path": str(coadd), "sha256": sha256(coadd)},
        "n_position_selected": int(len(hpxcat)), "n_process_qso_calls": len(calls), "skipped_targetids": skipped,
        "wave_shared_by_all_calls": bool(same_wave),
        "dtypes": {"wave": str(wave.dtype), "flux": str(calls[0]["flux"].dtype),
                   "noise_variance": str(calls[0]["noise_variance"].dtype), "pixel_mask": str(calls[0]["pixel_mask"].dtype),
                   "z_qso": type(calls[0]["z_qso"]).__name__},
        "dlaholder_kwargs": holder["kwargs"], "save_results_calls": rec.saved,
        "process_spectra_group_returned": "empty" if len(result) == 0 else f"{len(result)} rows",
        "constants": {k: getattr(constants, k) for k in ("zmin_qso", "zmax_qso", "search_minlam", "search_maxlam",
                                                         "bluesnr_min", "bluesnr_max", "redsnr_min", "redsnr_max",
                                                         "no_bal", "zwarning", "is_qso")},
    }
    (args.out / "oracle.json").write_text(json.dumps(info, indent=2, default=str) + "\n")
    print(json.dumps({k: info[k] for k in ("position", "n_position_selected", "n_process_qso_calls",
                                           "skipped_targetids", "dtypes", "wave_shared_by_all_calls")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
