"""Freeze a campaign's work list: the immutable run plan for the GPU Finder engine.

    bin/desi_py.sh kit/plan.py --out DIR [--shards N] [--positions P,P,...]

From the pinned QSO catalogue (sha256 checked), with the reader's verified selection
(kit/desi_reader.select_targets + group_key, equal row for row to the Nevis production selection):
  * every selected target in canonical order: index, position, TARGETID, Z (bitwise), row in its position;
  * one entry per position: coadd path, size, mtime, number of targets;
  * duplicate TARGETIDs (refused: the reader's association takes the first fibermap match, so a
    duplicate key would make the target ambiguous);
  * missing coadd files (refused; the campaign has no empty-pixel exception yet);
  * disjoint shards of whole positions, balanced on target count (largest first onto the lightest
    shard), for one-node array elements.
Coadd sha256 digests are not computed here (about 1.3k files on CFS): the node runner hashes each
coadd it reads and the receipt records it.
Writes DIR/plan.json, DIR/targets.npz and DIR/shards.tsv, read-only, with DIR/PLAN_SHA256SUMS.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT / "kit"))
import desi_reader  # noqa: E402


def git_head(path):
    head = (path / ".git" / "HEAD").read_text().strip() if (path / ".git").is_dir() else ""
    if head.startswith("ref: "):
        ref = path / ".git" / head[5:]
        return ref.read_text().strip() if ref.is_file() else head
    return head or None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--positions", help="comma-separated subset of positions (a pilot slice)")
    args = ap.parse_args(argv)
    p = desi_reader.pins()
    qsocat = p["NEVIS_QSO_CAT"]
    cat_sha = desi_reader.sha256(qsocat)
    if cat_sha != p["NEVIS_QSO_CAT_SHA256"]:
        raise SystemExit("QSO catalogue sha256 differs from its pin")
    sel = desi_reader.select_targets(qsocat)
    pos = desi_reader.group_key(sel["HPXPIXEL"], int(p["NEVIS_GROUP_NSIDE"])).astype(np.int64)
    tid = np.asarray(sel["TARGETID"], dtype=np.int64)
    z = np.asarray(sel["Z"], dtype=np.float64)
    uniq, counts = np.unique(tid, return_counts=True)
    dups = uniq[counts > 1]
    if dups.size:
        raise SystemExit(f"{dups.size} duplicate TARGETIDs in the selection, e.g. {dups[:5].tolist()}")
    if args.positions:
        keep_pos = np.array(sorted({int(x) for x in args.positions.split(",")}), dtype=np.int64)
        unknown = np.setdiff1d(keep_pos, pos)
        if unknown.size:
            raise SystemExit(f"positions with no selected target: {unknown.tolist()}")
        keep = np.isin(pos, keep_pos)
        pos, tid, z = pos[keep], tid[keep], z[keep]
    # canonical order = the Nevis production 'finder order': positions ascending (SELECTED_TARGETS.tsv's index
    # column is the rank of the position among the sorted positions), catalogue order within each position.
    # Checked: production rows sorted by (index, row) equal this order for every selected target.
    order = np.argsort(pos, kind="stable")
    pos, tid, z = pos[order], tid[order], z[order]
    positions, starts, ntargets = np.unique(pos, return_index=True, return_counts=True)
    row_in_position = np.arange(len(pos)) - np.repeat(starts, ntargets)
    entries, missing = [], []
    for q, n in zip(positions.tolist(), ntargets.tolist()):
        path = desi_reader.coadd_path(p["NEVIS_SPECTRA_ROOT"], p["NEVIS_SURVEY"], p["NEVIS_PROGRAM"], q)
        try:
            st = os.stat(path)
        except FileNotFoundError:
            missing.append(q)
            continue
        entries.append({"position": q, "n_targets": n, "coadd": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    if missing:
        raise SystemExit(f"{len(missing)} positions have no coadd file, e.g. {missing[:5]}")
    shards = [{"shard": k, "positions": [], "n_targets": 0} for k in range(max(1, args.shards))]
    for e in sorted(entries, key=lambda e: (-e["n_targets"], e["position"])):
        s = min(shards, key=lambda s: (s["n_targets"], s["shard"]))
        s["positions"].append(e["position"])
        s["n_targets"] += e["n_targets"]
    for s in shards:
        s["positions"].sort()
        if not s["positions"]:
            raise SystemExit(f"shard {s['shard']} is empty: fewer positions than shards")
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez(args.out / "targets.npz", index=np.arange(len(pos), dtype=np.int64), position=pos, targetid=tid, z=z,
             row_in_position=row_in_position.astype(np.int64))
    with (args.out / "shards.tsv").open("w") as fh:
        fh.write("shard\tn_positions\tn_targets\tpositions\n")
        for s in shards:
            fh.write(f"{s['shard']}\t{len(s['positions'])}\t{s['n_targets']}\t{','.join(map(str, s['positions']))}\n")
    plan = {
        "tool": "kit/plan.py",
        "kit_revision": git_head(KIT),
        "finder_revision": p.get("FINDER_SHA"),
        "qso_catalog": {"path": qsocat, "sha256": cat_sha},
        "selection": {"zmin_exclusive": desi_reader.ZMIN_QSO, "zmax_exclusive": desi_reader.ZMAX_QSO,
                      "group_nside": int(p["NEVIS_GROUP_NSIDE"]), "subset": args.positions or None,
                      "verified_against": "Nevis production SELECTED_TARGETS.tsv (kit/verify_reader.py --selection)"},
        "spectra_root": p["NEVIS_SPECTRA_ROOT"],
        "n_targets": int(len(pos)), "n_positions": len(entries),
        "max_targets_per_position": int(ntargets.max()),
        "positions": entries,
        "shards": [{k: s[k] for k in ("shard", "n_targets")} | {"n_positions": len(s["positions"])} for s in shards],
    }
    if not args.positions and plan["n_targets"] != int(p["NEVIS_N_SELECTED"]):
        raise SystemExit(f"selection {plan['n_targets']} differs from the pinned production count {p['NEVIS_N_SELECTED']}")
    (args.out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    sums = []
    for name in ("plan.json", "targets.npz", "shards.tsv"):
        sums.append(f"{desi_reader.sha256(args.out / name)}  {name}")
        os.chmod(args.out / name, 0o440)
    (args.out / "PLAN_SHA256SUMS").write_text("\n".join(sums) + "\n")
    os.chmod(args.out / "PLAN_SHA256SUMS", 0o440)
    print(json.dumps({k: plan[k] for k in ("n_targets", "n_positions", "max_targets_per_position", "shards")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
