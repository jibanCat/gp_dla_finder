"""Replay the frozen public DESI spectra, or regenerate their gold with the old GP."""

import argparse
import hashlib
import json
import platform
import sys
from importlib import resources
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from parity.likelihood_checks import check_sightline, compare_final
from parity.likelihood_tolerances import SELECTION_CUTS

from gp_dla_finder import Config, load_model, load_sample_grid
from gp_dla_finder.finder import Finder
from gp_dla_finder.gp.spectrum import Spectrum
from gp_dla_finder.samples import canonical_file_digest as sha256

FIXTURE = Path(__file__).resolve().parents[1] / "tests/data/desi_dr1_gp"
API = "https://astrosparcl.datalab.noirlab.edu/api/spectras/"
FIELDS = "sparcl_id,specid,redshift,ra,dec,wavelength,flux,ivar,mask,data_release"


def verify_file(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def read_manifest():
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    verify_file(
        Path(__file__).with_name("likelihood_tolerances.py"),
        manifest["tolerances_sha256"],
    )
    for filename, digest in manifest["asset_sha256"].items():
        asset = resources.files("gp_dla_finder.data").joinpath(*filename.split("/"))
        with resources.as_file(asset) as path:
            verify_file(path, digest)
    fields = manifest["config"].copy()
    for key in ("log_nhi_range", "tau_eb_factors"):
        fields[key] = tuple(fields[key])
    config = Config(**fields)
    if config.digest != manifest["scalar_digest"]:
        raise ValueError("frozen scalar configuration digest changed")
    if not manifest["targets"]:
        raise ValueError("a golden run needs at least one target")
    return manifest, config


def input_digest(record):
    """Canonical hash of the four arrays handed to both finders, in pixel order."""
    h = hashlib.sha256()
    for field, dtype in (
        ("wavelength", "<f8"),
        ("flux", "<f8"),
        ("ivar", "<f8"),
        ("mask", "?"),
    ):
        a = np.asarray(record[field], dtype=dtype)
        if a.ndim != 1:
            raise ValueError(f"{field} must be a pixel vector")
        h.update(np.array(a.size, dtype="<u8").tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def source_spectra(targets):
    body = json.dumps([t["sparcl_id"] for t in targets]).encode()
    url = f"{API}?include={FIELDS}&format=json&dataset_list=DESI-DR1"
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        rows = json.load(response)[1:]
    records = {int(r["specid"]): r for r in rows}
    if len(records) != len(rows) or set(records) != {t["targetid"] for t in targets}:
        raise ValueError("public archive returned different or duplicate TARGETIDs")
    for t in targets:
        r = records[t["targetid"]]
        if (
            r["data_release"] != "DESI-DR1"
            or r["sparcl_id"] != t["sparcl_id"]
            or [r["ra"], r["dec"], r["redshift"]] != [*t["sky"], t["z_qso"]]
            or input_digest(r) != t["spectrum_sha256"]
        ):
            raise ValueError(f"public spectrum changed for TARGETID {t['targetid']}")
    return records


def read_spectrum(t):
    file = FIXTURE / str(t["targetid"]) / "spectrum.npz"
    verify_file(file, t["spectrum_file_sha256"])
    with np.load(file, allow_pickle=False) as arrays:
        if input_digest(arrays) != t["spectrum_sha256"]:
            raise ValueError(f"input changed for TARGETID {t['targetid']}")
        return Spectrum(
            arrays["wavelength"],
            arrays["flux"],
            arrays["ivar"],
            t["z_qso"],
            arrays["mask"],
        )


def backend_config(config, backend, batch_size, voigt_backend="numpy"):
    """The frozen science configuration on one likelihood and Voigt backend.

    ``voigt_backend="torch"`` builds the absorber profiles on the likelihood
    device. It is compared with the same frozen scalar outputs as every other
    backend, so the report then bounds the likelihood and the Voigt changes
    together.
    """
    if backend == "scalar":
        if voigt_backend != "numpy":
            raise ValueError("the scalar backend uses the NumPy Voigt backend")
        return config
    if backend == "a100":
        import torch

        if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
            raise RuntimeError("A100 parity requires a visible NVIDIA A100")
    return config.replace(
        likelihood_backend="torch",
        likelihood_device="cuda" if backend == "a100" else "cpu",
        likelihood_batch_size=batch_size,
        voigt_backend=voigt_backend,
    )


def verify(manifest, config, backend, batch_size, out, voigt_backend="numpy"):
    cfg = backend_config(config, backend, batch_size, voigt_backend)
    finder = Finder(cfg)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for t in manifest["targets"]:
        tid = t["targetid"]
        path = FIXTURE / str(tid)
        for name in ("gold.json", "work.npz"):
            verify_file(path / name, t["gold_sha256"][name])
        reports.append(
            check_sightline(
                finder, read_spectrum(t), tid, t["sky"], path, out / f"{tid}.fits"
            )
        )
    result = {
        "reference": manifest["upstream_commit"],
        "manifest_sha256": sha256(FIXTURE / "manifest.json"),
        "backend": backend,
        "voigt_backend": voigt_backend,
        "config_digest": cfg.digest,
        "provenance": cfg.likelihood_provenance,
        "host": platform.platform(),
        "detection_thresholds": SELECTION_CUTS,
        "targets": reports,
        "passed": all(r["passed"] for r in reports),
    }
    if backend != "scalar":
        import torch

        result.update(
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name() if backend == "a100" else "cpu",
        )
    (out / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def regenerate(manifest, config, out, workers):
    from parity.public_desi_reference import generate, prior_inputs
    from parity.test_desi_filter_catalogue import REFERENCE_COMMIT

    if manifest["upstream_commit"] != REFERENCE_COMMIT:
        raise ValueError("reference checkout and manifest require different commits")
    out.mkdir(parents=True, exist_ok=False)
    # Fetch the original inputs again and validate them against the frozen exports.
    records = source_spectra(manifest["targets"])
    for file in manifest["upstream_prior_sources"]:
        dest = out / file["name"]
        with urlopen(file["url"], timeout=90) as remote:
            dest.write_bytes(remote.read())
        verify_file(dest, file["sha256"])
    priors = prior_inputs(out)
    model, grid = load_model(manifest["model"]), load_sample_grid(config.sample_grid)
    results = []
    for t in manifest["targets"]:
        tid = t["targetid"]
        r = records[tid]
        spectrum = Spectrum(
            r["wavelength"], r["flux"], r["ivar"], t["z_qso"], r["mask"]
        )
        new = generate(
            out / str(tid),
            spectrum,
            tid,
            t["sky"],
            config,
            model,
            grid,
            priors,
            workers,
        )
        frozen = FIXTURE / str(tid) / "gold.json"
        verify_file(frozen, t["gold_sha256"]["gold.json"])
        old = json.loads(frozen.read_text())
        issues = compare_final(old["final"], new["final"])
        if old["winning_tuple"] != new["winning_tuple"]:
            issues.append("ordered winning grid tuple")
        results.append({"targetid": tid, "mismatches": issues})
    (out / "regeneration.json").write_text(json.dumps(results, indent=2) + "\n")
    return all(not r["mismatches"] for r in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser(
        "check", help="Compare a Finder with the frozen old-GP outputs"
    )
    check.add_argument(
        "--backend", choices=("scalar", "torch-cpu", "a100"), required=True
    )
    check.add_argument("--batch-size", type=int, default=128)
    check.add_argument("--voigt-backend", choices=("numpy", "torch"), default="numpy")
    old = sub.add_parser(
        "regenerate", help="Run the pinned old GP on the same public data"
    )
    old.add_argument("--workers", type=int, default=2)
    for p in (check, old):
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest, cfg = read_manifest()
    if args.command == "regenerate":
        passed = regenerate(manifest, cfg, args.out, args.workers)
    else:
        result = verify(
            manifest, cfg, args.backend, args.batch_size, args.out, args.voigt_backend
        )
        passed = result["passed"]
    print(f"{args.command}: {'PASS' if passed else 'FAIL'} ({args.out})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
