"""DESI spectra reader for the GPU Finder engine (Nevis and mock layouts), on the pinned DESI stack.

    bin/desi_py.sh kit/desi_reader.py --position P [--max-targets N] --out DIR    # Nevis: writes reader.npz/.json
    bin/desi_py.sh kit/desi_reader.py --mock KEY --position I --out DIR           # mock KEY of pins.env, I-th file

Reproduces the production DESI I/O layer of the reference pipeline (science 0407d33:
desi-DLAGP.read_catalog with balmask off, _hpx_group, dlasearch.dlasearch_hpx and
process_spectra_group) without importing it. Every DESI-specific step is the pinned DESI software:
desispec.io.read_spectra and desispec.coaddition.coadd_cameras (with the reference's resample fallback
when coadd_cameras raises and resolution data exist). What this module adds is only selection,
association and the reference pipeline's own non-DESI rules, transcribed and checked against the
reference by kit/verify_reader.py:
  * selection   2.0 < Z < 4.25 strictly, catalogue order kept (constants.zmin_qso/zmax_qso; no BAL,
                ZWARN or SPECTYPE cut: no_bal, zwarning and is_qso are False in production);
  * grouping    NESTED nside-16 parent pixel HPXPIXEL // 16; coadd at <root>/<P//100>/<P>/coadd-main-dark-<P>.fits;
  * association the FIRST fibermap row whose TARGETID matches (the reference's np.nonzero(...)[0][0]);
                the number of matches is recorded, so a duplicate cannot pass silently;
  * mask        pixel_mask = (coadd mask != 0) | (ivar == 0); no BAL masking (BALMASK false in production);
  * skip rule   skipped when fewer than 20% of the pixels with rest wavelength in [900, 1230] A have
                ivar != 0 (np.ma.masked_inside, inclusive, over pixels with rest wavelength > 900 A);
  * SNRs        SNR_FOREST = mean(flux*sqrt(ivar)) over ivar != 0 and rest [1040, 1205] A;
                SNR_REDSIDE likewise over [1420, 1480] A (the catalogue columns).
Mock layout (science 891db99: desi-DLAGP.read_mock_catalog, the file list built in main(), and
dlasearch.dlasearch_mock). The per-target rules above are shared; what differs is:
  * catalogue   <mockdir>/zcat.fits, columns TARGETID, RA, DEC, Z, or TARGETID, TARGET_RA, TARGET_DEC, Z
                when the first set is absent (2LPT and Saclay); the same strict redshift window;
  * positions   the populated <mockdir>/spectra-16/<hp//100>/<hp>/spectra-16-<hp>.fits files sorted by
                integer pixel; a position is an INDEX into that list, not a pixel number;
  * targets     the selected catalogue rows whose TARGETID is in the file's fibermap, in catalogue order;
  * cameras     coadd_cameras raises on the mock wavelength grids and the spectra files carry no
                resolution HDU, so the reference attaches the truth file's per-camera resolution to
                every spectrum and calls resample_spectra_lin_or_log(linear_step=0.8, fast=True). It does
                NOT coadd afterwards. That route zeroes the ivar of masked pixels and returns an all-zero
                mask, so the pixel mask is ivar == 0 alone. Which route ran is recorded per file.
Finder input per target: Spectrum(wavelength=wave_brz, flux, ivar, z_qso, mask=pixel_mask). The reader
also keeps the reference's noise variance (NaN where ivar == 0, else 1/ivar as the reference computes
it) so the Finder's own Spectrum.noise_variance can be checked against it.
"""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1]

ZMIN_QSO, ZMAX_QSO = 2.0, 4.25
SEARCH_MINLAM, SEARCH_MAXLAM = 900.0, 1230.0
BLUESNR = (1040.0, 1205.0)
REDSNR = (1420.0, 1480.0)
MIN_UNMASKED_FRACTION = 0.2
SKIP_HDUS = ["EXP_FIBERMAP", "SCORES", "EXTRA_CATALOG"]
CATALOG_COLUMNS = ["TARGETID", "TARGET_RA", "TARGET_DEC", "Z", "HPXPIXEL", "SPECTYPE", "ZWARN"]
# read_mock_catalog tries the first set and falls back to the second
MOCK_CATALOG_COLUMNS = (["TARGETID", "RA", "DEC", "Z"], ["TARGETID", "TARGET_RA", "TARGET_DEC", "Z"])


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


def select_targets(qsocat):
    """The reference's read_catalog(balmask=False, bytile=False): columns read, redshift window applied."""
    import fitsio
    cat = fitsio.read(qsocat, ext=1, columns=CATALOG_COLUMNS)
    keep = (cat["Z"] > ZMIN_QSO) & (cat["Z"] < ZMAX_QSO)
    return cat[keep]


def select_mock_targets(qsocat):
    """The reference's read_mock_catalog(balmask=False): first column set present, redshift window applied."""
    import fitsio
    present = fitsio.FITS(qsocat)[1].get_colnames()
    columns = next(c for c in MOCK_CATALOG_COLUMNS if set(c) <= set(present))
    cat = fitsio.read(qsocat, ext=1, columns=columns)
    keep = (cat["Z"] > ZMIN_QSO) & (cat["Z"] < ZMAX_QSO)
    return cat[keep]


def mock_spectra_files(mockdir):
    """Populated spectra-16 files sorted by integer pixel: the list the reference slices by position."""
    root = os.path.join(mockdir, "spectra-16")
    files = {}
    for level1 in os.listdir(root):
        for level2 in os.listdir(os.path.join(root, level1)):
            path = os.path.join(root, level1, level2, f"spectra-16-{level2}.fits")
            if os.path.exists(path):
                files[int(level2)] = path
    return [files[pixel] for pixel in sorted(files)]


def mock_file_targets(specfile, selected):
    """dlasearch_mock: the selected catalogue rows present in the file's fibermap, catalogue order kept."""
    import desispec.io
    fibermap = desispec.io.read_fibermap(specfile)
    return selected[np.isin(selected["TARGETID"], fibermap["TARGETID"])]


def group_key(hpxpixel, group_nside):
    if group_nside == 64:
        return np.asarray(hpxpixel)
    if group_nside == 16:
        return np.asarray(hpxpixel) // 16
    raise ValueError(f"group_nside must be 64 or 16, got {group_nside}")


def coadd_path(root, survey, program, position):
    return os.path.join(root, str(position // 100), str(position), f"coadd-{survey}-{program}-{position}.fits")


def read_coadd(coaddpath, targetids):
    """desispec read + camera combination, with the reference's two fallbacks; returns (specobj, route)."""
    import desispec.io
    import fitsio
    from desispec.coaddition import coadd_cameras, resample_spectra_lin_or_log
    specobj = desispec.io.read_spectra(coaddpath, targetids=targetids, skip_hdus=SKIP_HDUS)

    def resample(spectra):
        return resample_spectra_lin_or_log(spectra, linear_step=0.8, wave_min=np.min(spectra.wave["b"]),
                                           wave_max=np.max(spectra.wave["z"]), fast=True)

    try:
        return coadd_cameras(specobj), "coadd_cameras"
    except Exception as error:  # the reference catches everything here; we record what happened
        if specobj.resolution_data is not None:
            return coadd_cameras(resample(specobj)), f"resample_fallback ({type(error).__name__})"
        # Mock spectra files: no resolution HDU. The reference broadcasts the truth file's per-camera
        # resolution to every spectrum, resamples, and stops there (no coadd_cameras afterwards).
        truthfile = coaddpath.replace("spectra-16-", "truth-16-")
        if not os.path.exists(truthfile):
            raise RuntimeError(f"coadd_cameras failed, no resolution data and no truth file: {error!r}") from error
        specobj.resolution_data = {}
        for cam in ("b", "r", "z"):
            tres = fitsio.read(truthfile, ext=f"{cam}_RESOLUTION")
            nspec, npix = specobj.flux[cam].shape
            specobj.resolution_data[cam] = np.broadcast_to(tres, (nspec, tres.shape[0], npix)).astype(float)
        return resample(specobj), f"mock_fast_resample ({type(error).__name__})"


@dataclass
class Target:
    targetid: int
    z_qso: float
    status: str               # "ok", "masked_skip" or "not_found"
    n_matches: int
    unmasked_fraction: float
    flux: np.ndarray = None
    ivar: np.ndarray = None
    pixel_mask: np.ndarray = None
    noise_variance_ref: np.ndarray = None
    snr_forest: float = np.nan
    snr_redside: float = np.nan


def reference_snr(flux, ivar, wave_rf, window):
    sel = np.logical_and(ivar != 0, np.ma.masked_inside(wave_rf, *window).mask)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.mean(flux[sel] * np.sqrt(ivar[sel]))


def read_position(coaddpath, targets):
    """Per-target Finder inputs for one coadd file, in catalogue order."""
    specobj, route = read_coadd(coaddpath, targets["TARGETID"])
    wave = specobj.wave["brz"]
    fibermap_tid = np.asarray(specobj.fibermap["TARGETID"])
    out = []
    for row in targets:
        tid, z = int(row["TARGETID"]), row["Z"]
        matches = np.nonzero(fibermap_tid == tid)[0]
        if matches.size == 0:
            out.append(Target(tid, float(z), "not_found", 0, np.nan))
            continue
        idx = matches[0]
        flux = specobj.flux["brz"][idx]
        ivar = specobj.ivar["brz"][idx]
        wave_rf = wave / (1 + z)
        pixel_mask = specobj.mask["brz"][idx].astype(np.bool_)
        zero = ivar == 0
        noise_variance = np.zeros(ivar.shape)
        noise_variance[:] = np.nan
        noise_variance[~zero] = 1 / ivar[~zero]
        pixel_mask[zero] = True
        fitmask = wave_rf > SEARCH_MINLAM
        searchmask = np.ma.masked_inside(wave_rf[fitmask], SEARCH_MINLAM, SEARCH_MAXLAM).mask
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.sum(ivar[fitmask][searchmask] != 0) / np.sum(searchmask)
        status = "masked_skip" if frac < MIN_UNMASKED_FRACTION else "ok"
        t = Target(tid, float(z), status, int(matches.size), float(frac), flux=flux, ivar=ivar,
                   pixel_mask=pixel_mask, noise_variance_ref=noise_variance)
        if status == "ok":
            t.snr_forest = float(reference_snr(flux, ivar, wave_rf, BLUESNR))
            t.snr_redside = float(reference_snr(flux, ivar, wave_rf, REDSNR))
        out.append(t)
    return wave, out, route


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--position", type=int, required=True,
                    help="Nevis: NESTED nside-16 pixel; mock: index into the sorted spectra-16 file list")
    ap.add_argument("--mock", metavar="KEY", help="read the mock whose directory is pinned as MOCK_<KEY>_DIR")
    ap.add_argument("--max-targets", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-catalog-hash", action="store_true")
    ap.add_argument("--selection-out", type=Path, help="also write the full selection (TARGETID, Z, position) as .npz")
    args = ap.parse_args(argv)
    p = pins()
    if args.mock:
        mockdir = p[f"MOCK_{args.mock}_DIR"]
        qsocat, cat_pin = os.path.join(mockdir, p["MOCK_QSOCAT_NAME"]), p[f"MOCK_{args.mock}_QSOCAT_SHA256"]
    else:
        qsocat, cat_pin = p["NEVIS_QSO_CAT"], p["NEVIS_QSO_CAT_SHA256"]
    cat_sha = None
    if not args.skip_catalog_hash:
        cat_sha = sha256(qsocat)
        if cat_sha != cat_pin:
            raise SystemExit("QSO catalogue sha256 differs from its pin")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mock:
        if args.selection_out:
            raise SystemExit("--selection-out is for the Nevis layout")
        selected = select_mock_targets(qsocat)
        coadd = mock_spectra_files(mockdir)[args.position]
        targets = mock_file_targets(coadd, selected)
    else:
        selected = select_targets(qsocat)
        groups = group_key(selected["HPXPIXEL"], int(p["NEVIS_GROUP_NSIDE"]))
        if args.selection_out:
            np.savez(args.selection_out, targetid=selected["TARGETID"].astype(np.int64),
                     z=selected["Z"].astype(np.float64), position=groups.astype(np.int64))
        targets = selected[groups == args.position]
        coadd = coadd_path(p["NEVIS_SPECTRA_ROOT"], p["NEVIS_SURVEY"], p["NEVIS_PROGRAM"], args.position)
    if args.max_targets:
        targets = targets[: args.max_targets]
    wave, records, route = read_position(coadd, targets)
    ok = [r for r in records if r.status == "ok"]
    # sky position as the catalogue gives it (records follow the catalogue rows one for one)
    ra_name, dec_name = ("RA", "DEC") if "RA" in targets.dtype.names else ("TARGET_RA", "TARGET_DEC")
    is_ok = np.array([r.status == "ok" for r in records], dtype=bool)
    np.savez(
        args.out / "reader.npz",
        wave=wave,
        targetid=np.array([r.targetid for r in ok], dtype=np.int64),
        z_qso=np.array([r.z_qso for r in ok], dtype=np.float64),
        ra=np.asarray(targets[ra_name], dtype=np.float64)[is_ok],
        dec=np.asarray(targets[dec_name], dtype=np.float64)[is_ok],
        flux=np.stack([r.flux for r in ok]), ivar=np.stack([r.ivar for r in ok]),
        pixel_mask=np.stack([r.pixel_mask for r in ok]),
        noise_variance_ref=np.stack([r.noise_variance_ref for r in ok]),
        snr_forest=np.array([r.snr_forest for r in ok]), snr_redside=np.array([r.snr_redside for r in ok]),
        selected_targetid=np.array([r.targetid for r in records], dtype=np.int64),
        selected_z=np.array([r.z_qso for r in records], dtype=np.float64),
        status=np.array([r.status for r in records]),
        n_matches=np.array([r.n_matches for r in records]),
        unmasked_fraction=np.array([r.unmasked_fraction for r in records]),
    )
    import desispec
    info = {
        "tool": "kit/desi_reader.py", "layout": f"mock {args.mock}" if args.mock else "nevis",
        "position": args.position, "max_targets": args.max_targets,
        "desi_stack": {"env": f"{p['DESI_ENV_SCRIPT']} {p['DESI_ENV_VERSION']}", "python": sys.version.split()[0],
                       "numpy": np.__version__, "desispec": desispec.__version__},
        "qso_catalog": {"path": qsocat, "sha256": cat_sha, "n_selected_total": int(len(selected))},
        "coadd": {"path": coadd, "sha256": sha256(coadd), "route": route},
        "counts": {s: int(sum(r.status == s for r in records)) for s in ("ok", "masked_skip", "not_found")},
        "max_fibermap_matches": int(max(r.n_matches for r in records)),
        "dtypes": {"wave": str(wave.dtype), "flux": str(ok[0].flux.dtype), "ivar": str(ok[0].ivar.dtype)},
        "wave_strictly_increasing": bool(np.all(np.diff(wave) > 0)),
    }
    (args.out / "reader.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
