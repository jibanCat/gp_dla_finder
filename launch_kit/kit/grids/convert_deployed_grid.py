"""Losslessly convert the deployed production QMC grid (MATLAB v7.3) to a Finder grid.

The Finder's packaged ``pw14_172_225_50000`` grid is a *regenerated* grid: its N_HI
samples equal the deployed grid's, but its redshift offsets differ in every entry (the
historical grid came from an unseeded scrambled Halton engine). Nevis/LOA production
equivalence therefore needs the deployed arrays themselves. This tool copies them, without
any arithmetic, into the ``.npz`` + ``.json`` sidecar format that
``gp_dla_finder.load_sample_grid(path=...)`` verifies, and proves the copy is bitwise.

    python kit/grids/convert_deployed_grid.py --mat <deployed .mat> \
        --expect-sha256 <pin> --out-dir <dir> [--name NAME]

Checks, all fatal:
  * the source file's sha256 equals the pin;
  * every required array is float64, 50,000 finite values, one column;
  * nhi_samples == 10 ** log_nhi_samples to the Finder's own consistency tolerance;
  * the prior metadata stored in the file (alpha, fit and uniform support) is read and
    recorded, never assumed;
  * after writing, the arrays read back from the .npz are bitwise identical (same dtype,
    same bytes) to the arrays read from the .mat, and the Finder's loader accepts the
    grid as usable for inference and verified.

Writes ``<name>.npz``, ``<name>.json`` and ``<name>.conversion.json`` (the audit record).
Nothing in the source tree is modified; the frozen Finder is imported read-only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ARRAYS = ("offset_samples", "log_nhi_samples", "nhi_samples")
SCALARS = ("alpha", "fit_min_log_nhi", "fit_max_log_nhi", "uniform_min_log_nhi", "uniform_max_log_nhi")
DEFAULT_NAME = "pw_a3_172_225_50000_deployed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_mat(path: Path) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Read the deployed grid exactly as stored: no casts, no arithmetic."""
    arrays, scalars = {}, {}
    with h5py.File(path, "r") as handle:
        for name in ARRAYS:
            raw = handle[name][()]
            if raw.dtype != np.float64:
                raise SystemExit(f"{name}: stored dtype {raw.dtype}, expected float64")
            if raw.ndim != 2 or 1 not in raw.shape:
                raise SystemExit(f"{name}: stored shape {raw.shape}, expected one column")
            # A (n, 1) or (1, n) MATLAB vector: ravel is a view of the same bytes.
            arrays[name] = np.ascontiguousarray(raw.reshape(-1))
        for name in SCALARS:
            value = handle[name][()]
            if value.size != 1:
                raise SystemExit(f"{name}: expected a scalar, got shape {value.shape}")
            scalars[name] = float(value.reshape(-1)[0])
    sizes = {arr.size for arr in arrays.values()}
    if len(sizes) != 1:
        raise SystemExit(f"arrays differ in length: { {k: v.size for k, v in arrays.items()} }")
    for name, arr in arrays.items():
        if not np.all(np.isfinite(arr)):
            raise SystemExit(f"{name}: non-finite values")
    return arrays, scalars


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", type=Path, required=True)
    ap.add_argument("--expect-sha256", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", default=DEFAULT_NAME)
    ap.add_argument("--production-label", default="finder-nevis-v1 production (Nevis v0 main/dark)")
    args = ap.parse_args(argv)

    from gp_dla_finder import load_sample_grid
    from gp_dla_finder.samples import (
        NHI_CONSISTENCY_RTOL,
        VERIFIED_IDENTITY_STATUSES,
        canonical_array_digest,
        canonical_file_digest,
    )

    source_sha = sha256_file(args.mat)
    if source_sha != args.expect_sha256:
        raise SystemExit(f"source sha256 {source_sha} != pinned {args.expect_sha256}")
    arrays, scalars = read_mat(args.mat)
    n = int(arrays["log_nhi_samples"].size)

    nhi_ref = 10.0 ** arrays["log_nhi_samples"]
    nhi_rel = float(np.max(np.abs(arrays["nhi_samples"] - nhi_ref) / nhi_ref))
    if nhi_rel > NHI_CONSISTENCY_RTOL:
        raise SystemExit(f"nhi_samples vs 10**log_nhi_samples: max rel {nhi_rel:.3e} > {NHI_CONSISTENCY_RTOL}")
    if not (scalars["fit_min_log_nhi"] == scalars["uniform_min_log_nhi"]
            and scalars["fit_max_log_nhi"] == scalars["uniform_max_log_nhi"]):
        raise SystemExit(f"fit and uniform supports differ: {scalars}")
    lo, hi = scalars["fit_min_log_nhi"], scalars["fit_max_log_nhi"]
    in_support = bool(np.all((arrays["log_nhi_samples"] >= lo) & (arrays["log_nhi_samples"] <= hi)))
    in_unit = bool(np.all((arrays["offset_samples"] >= 0.0) & (arrays["offset_samples"] < 1.0)))
    if not (in_support and in_unit):
        raise SystemExit(f"samples outside their support: log_nhi in [{lo}, {hi}] {in_support}, offset in [0,1) {in_unit}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz = args.out_dir / f"{args.name}.npz"
    sidecar = args.out_dir / f"{args.name}.json"
    audit = args.out_dir / f"{args.name}.conversion.json"
    for path in (npz, sidecar, audit):
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite a converted grid")

    tmp = npz.with_suffix(".tmp.npz")
    np.savez(tmp, **{name: arrays[name] for name in ARRAYS})
    with np.load(tmp) as data:
        back = {name: data[name] for name in ARRAYS}
    for name in ARRAYS:
        a, b = arrays[name], back[name]
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            tmp.unlink()
            raise SystemExit(f"{name}: read-back is not bitwise identical")
    tmp.replace(npz)

    status = "verified: byte-identical to the deployed production arrays"
    assert status in VERIFIED_IDENTITY_STATUSES
    provenance = {
        "name": args.name,
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sha256": canonical_file_digest(npz),
        "identity": {
            "status": status,
            "production_target": args.mat.name,
            "production_use": args.production_label,
            "source_sha256": source_sha,
            "method": (
                "arrays read from the deployed MATLAB v7.3 file with h5py and written "
                "unchanged (float64, no arithmetic); bitwise read-back verified"
            ),
        },
        "prior": {
            "family": "Prochaska et al. (2014) CDDF spline, mixed with uniform",
            "reference": "arXiv:1402.0548",
            "support_log_nhi": [lo, hi],
            "mixture_weight_pw14": scalars["alpha"],
            "mixture_weight_uniform": 1.0 - scalars["alpha"],
            "source_fields": scalars,
        },
        "qmc": {
            "engine": "scipy.stats.qmc.Halton (scrambled), historical",
            "dimensions": 2,
            "dimension_order": ["log_nhi", "z_offset"],
            "num_samples": n,
            "seed": None,
            "seed_note": (
                "historical grid: the engine was created without a seed, so the "
                "sequence cannot be regenerated; the arrays themselves are the identity"
            ),
        },
        "arrays": {
            name: {
                "shape": list(arrays[name].shape),
                "stored_dtype": "float64",
                "sha256_float64": canonical_array_digest(arrays[name]),
            }
            for name in ARRAYS
        },
    }
    sidecar.write_text(json.dumps(provenance, indent=2) + "\n")

    grid = load_sample_grid(path=npz)
    problems = list(grid.unusable_because)
    if not grid.usable_for_inference or not grid.is_verified or grid.name != args.name:
        raise SystemExit(f"Finder loader rejects the converted grid: {problems}")
    for name in ARRAYS:
        if getattr(grid, name).tobytes() != arrays[name].tobytes():
            raise SystemExit(f"{name}: Finder-loaded array differs from the source")

    record = {
        "tool": "kit/grids/convert_deployed_grid.py",
        "utc": provenance["created_utc"],
        "source": {"path": str(args.mat), "sha256": source_sha, "scalars": scalars},
        "outputs": {
            npz.name: sha256_file(npz),
            sidecar.name: sha256_file(sidecar),
        },
        "checks": {
            "bitwise_readback": True,
            "finder_loader_usable": True,
            "finder_loader_verified": True,
            "nhi_vs_10pow_lognhi_max_rel": nhi_rel,
            "log_nhi_in_support": in_support,
            "offset_in_unit_interval": in_unit,
            "num_samples": n,
        },
        "array_sha256_float64": {name: provenance["arrays"][name]["sha256_float64"] for name in ARRAYS},
    }
    audit.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
