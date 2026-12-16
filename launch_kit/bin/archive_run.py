"""Archive one terminated smoke/A100 run from the PSCRATCH campaign subdirectory to CFS, verified.

    archive_run.py --kind {smoke,a100,packing,voigt,mock} --job JOBID              # PSCRATCH -> CFS archive, then verify
    archive_run.py --kind {smoke,a100,packing,voigt,mock} --job JOBID --in-place   # seal a run already written on CFS

A run is the frozen protocol's output set under <root>/gp-dla-a100/:
    <job>/  <job>.kit/  <job>.runtime/  <job>.revision.txt  <job>.slurm.txt
(.kit and .runtime are optional). The copy refuses to overwrite, refuses symlinks, requires the job to
have terminated (sacct), hashes every source file before and after the copy and every archived file,
and fails unless all three agree file for file. It then writes, beside the run in the archive:
    <job>.ARCHIVE_SHA256SUMS   sha256sum-format manifest, paths relative to gp-dla-a100/
    <job>.ARCHIVE.json         source, destination, counts, bytes, kit commit, verification result
and makes the archived files read-only. The PSCRATCH source is left in place.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
TERMINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED",
            "BOOT_FAIL", "DEADLINE")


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


def items(root, job):
    names = [f"{job}", f"{job}.kit", f"{job}.runtime", f"{job}.revision.txt", f"{job}.slurm.txt"]
    found = [root / n for n in names if (root / n).exists()]
    if root / f"{job}" not in found:
        raise SystemExit(f"{root / job} does not exist")
    return found


def manifest(root, paths):
    """{relative path: (size, sha256)} for every regular file under the given items."""
    out = {}
    for item in paths:
        walk = [item] if item.is_file() else sorted(p for p in item.rglob("*"))
        for p in walk:
            st = p.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise SystemExit(f"refusing symlink {p}")
            if stat.S_ISREG(st.st_mode):
                out[str(p.relative_to(root))] = (st.st_size, sha256(p))
    return out


def job_state(job):
    text = subprocess.run(["sacct", "-X", "-n", "-P", "-j", str(job), "--format=JobIDRaw,State"],
                          check=True, capture_output=True, text=True, timeout=120).stdout
    for line in text.splitlines():
        jid, state = line.split("|")
        if jid == str(job):
            return state.split()[0]
    return "UNKNOWN"


def seal(paths):
    for item in paths:
        walk = [item] if item.is_file() else [item, *item.rglob("*")]
        for p in walk:
            mode = p.lstat().st_mode
            p.chmod(stat.S_IMODE(mode) & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=("smoke", "a100", "packing", "voigt", "mock"))
    ap.add_argument("--job", required=True)
    ap.add_argument("--in-place", action="store_true")
    args = ap.parse_args(argv)
    p = pins()
    archive_root = Path(p[{"smoke": "SMOKE_ARCHIVE", "a100": "A100_ARCHIVE", "packing": "PACKING_ARCHIVE",
                           "voigt": "VOIGT_ROOT", "mock": "MOCK_ROOT"}[args.kind]]) / "gp-dla-a100"
    if not str(archive_root).startswith(p["WRITE_ROOT_CFS"] + "/"):
        raise SystemExit(f"archive {archive_root} outside the CFS write root")
    state = job_state(args.job)
    if state not in TERMINAL:
        raise SystemExit(f"job {args.job} has not terminated (sacct state {state})")
    sums = archive_root / f"{args.job}.ARCHIVE_SHA256SUMS"
    record = archive_root / f"{args.job}.ARCHIVE.json"
    if sums.exists() or record.exists():
        raise SystemExit(f"{args.job} is already archived ({sums})")

    if args.in_place:
        source_root = archive_root
        dest_paths = items(archive_root, args.job)
        before = manifest(archive_root, dest_paths)
        after = before
        copied = before
    else:
        source_root = Path(p["PSCRATCH_RUN_ROOT"]) / "gp-dla-a100"
        src_paths = items(source_root, args.job)
        for s in src_paths:
            if (archive_root / s.name).exists():
                raise SystemExit(f"{archive_root / s.name} exists; refusing to overwrite")
        before = manifest(source_root, src_paths)
        archive_root.mkdir(parents=True, exist_ok=True)
        cmd = ["rsync", "-a", "--no-links", "--chmod=Dg+rxs,Fg+r,o-rwx", *[str(s) for s in src_paths],
               str(archive_root) + "/"]
        subprocess.run(cmd, check=True, timeout=7200)
        after = manifest(source_root, src_paths)
        dest_paths = [archive_root / s.name for s in src_paths]
        copied = manifest(archive_root, dest_paths)

    problems = []
    if before != after:
        problems.append("source changed during the copy")
    missing = sorted(set(before) - set(copied))
    extra = sorted(set(copied) - set(before))
    differ = sorted(k for k in set(before) & set(copied) if before[k] != copied[k])
    if missing:
        problems.append(f"{len(missing)} files missing in the archive: {missing[:5]}")
    if extra:
        problems.append(f"{len(extra)} unexpected files in the archive: {extra[:5]}")
    if differ:
        problems.append(f"{len(differ)} files differ (size or sha256): {differ[:5]}")
    if not copied:
        problems.append("no files")

    sums.write_text("".join(f"{h}  {rel}\n" for rel, (_, h) in sorted(copied.items())))
    kit_commit = subprocess.run(["git", "-C", str(KIT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    rec = {
        "job": args.job, "kind": args.kind, "sacct_state": state,
        "mode": "in-place seal" if args.in_place else "PSCRATCH -> CFS copy",
        "source_root": str(source_root), "archive_root": str(archive_root),
        "items": [x.name for x in dest_paths],
        "n_files": len(copied), "bytes": sum(s for s, _ in copied.values()),
        "manifest": sums.name, "manifest_sha256": sha256(sums),
        "verified": not problems, "problems": problems,
        "kit_commit": kit_commit,
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    record.write_text(json.dumps(rec, indent=2) + "\n")
    if not problems:
        seal(dest_paths + [sums, record])
    print(json.dumps({k: rec[k] for k in ("job", "mode", "n_files", "bytes", "verified", "problems")}, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
