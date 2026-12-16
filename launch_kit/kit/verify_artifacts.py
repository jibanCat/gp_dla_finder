"""Verify that an archived smoke/A100 run is complete and intact, on its CFS copy.

    python -B kit/verify_artifacts.py --kind {smoke,a100,packing} --job JOBID [--expect-sha256-manifest]

Reads only; writes <job>.VERIFY.json beside the run in the archive (or prints it with --dry). An earlier
verdict is never overwritten: a later run of the verifier writes <job>.VERIFY.2.json, .3, and so on,
each naming the kit revision that produced it. Checks:
  integrity   every file listed in <job>.ARCHIVE_SHA256SUMS hashes to its recorded value, and no
              unlisted file has appeared (run after bin/archive_run.py);
  revision    <job>.revision.txt names the pinned Finder commit with a clean tree;
  grid        grid.json is complete and passed, with no failures; every cell trial and the
              confirmation validated every attempted spectrum;
  samples     samples.xml: every test passed, none skipped; every recorded sample's batched and single
              CUDA log likelihood within the frozen SAMPLE_LOG_LIKELIHOOD_ATOL of the reference;
  replay      each parity-b*/report.json passed on all its targets;
  profiler    for every diagnostics entry: the .nsys-rep exists and is non-empty, its .sqlite export
              opens read-only, passes PRAGMA quick_check, and holds kernel, memcpy (HtoD and DtoH)
              and runtime-API activity; the profile.json summary exists and covers the validated
              spectra; the export log reports no error;
  runtime     the runtime records the run should have: for the smoke, the kit wrapper's batch-step
              snapshot (taken before it sets the Finder path) and its srun steps; for the frozen A100
              script, its single srun step (all of a100_grid runs inside it; the batch step only sets
              up the shell). Every record shows SCRATCH resolved to the approved PSCRATCH run root and
              this job's id; every srun step, where Finder code runs, also shows the campaign venv's
              python with the pinned Finder checkout first on PYTHONPATH. Each visible GPU's FP64
              matmul agrees with numpy to 1e-9 relative;
  smoke only  the kit wrapper's exit.txt reports rc_grid=0.
Tolerances come from the frozen checkout (parity/likelihood_tolerances.py), imported without writing
bytecode into it.
"""

import argparse
import hashlib
import html
import json
import re
import sqlite3
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]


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


class Checks:
    def __init__(self):
        self.items = []

    def add(self, group, name, ok, detail=""):
        self.items.append({"group": group, "check": name, "ok": bool(ok), "detail": detail})
        return ok

    @property
    def passed(self):
        return all(i["ok"] for i in self.items)


def check_integrity(c, root, job):
    sums = root / f"{job}.ARCHIVE_SHA256SUMS"
    if not c.add("integrity", "manifest present", sums.is_file(), str(sums)):
        return
    listed = {}
    for line in sums.read_text().splitlines():
        h, rel = line.split("  ", 1)
        listed[rel] = h
    bad = [rel for rel, h in listed.items() if not (root / rel).is_file() or sha256(root / rel) != h]
    c.add("integrity", "every listed file matches its sha256", not bad, f"{len(listed)} files; mismatched {bad[:5]}")
    present = set()
    for name in (f"{job}", f"{job}.kit", f"{job}.runtime"):
        d = root / name
        if d.is_dir():
            present |= {str(p.relative_to(root)) for p in d.rglob("*") if p.is_file()}
    for name in (f"{job}.revision.txt", f"{job}.slurm.txt"):
        if (root / name).is_file():
            present.add(name)
    extra = sorted(present - set(listed))
    c.add("integrity", "no unlisted files", not extra, f"unlisted {extra[:5]}")


def check_revision(c, root, job, p):
    path = root / f"{job}.revision.txt"
    if not c.add("revision", "revision record present", path.is_file()):
        return
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    c.add("revision", "pinned Finder commit", lines and lines[0] == p["FINDER_SHA"], lines[0] if lines else "")
    c.add("revision", "clean tree", len(lines) == 1, f"{len(lines) - 1} status lines")


def check_grid(c, out):
    path = out / "grid.json"
    if not c.add("grid", "grid.json present", path.is_file()):
        return None
    g = json.loads(path.read_text())
    c.add("grid", "status complete and passed", g.get("status") == "complete" and g.get("passed") is True,
          f"status={g.get('status')} passed={g.get('passed')}")
    c.add("grid", "no failures", not g.get("failures"), json.dumps(g.get("failures"))[:300])
    bad = []
    for cell in g.get("cells", []):
        for t in cell.get("trials", []):
            rep = json.loads((out / t["report"]).read_text()) if "report" in t else t
            if not rep.get("passed") or rep.get("validated") != rep.get("attempted"):
                bad.append(t.get("report", "?"))
    c.add("grid", "every cell trial validated every spectrum", not bad and g.get("cells"),
          f"{sum(len(x.get('trials', [])) for x in g.get('cells', []))} trials; bad {bad[:3]}")
    conf = g.get("confirmation") or {}
    rep = json.loads((out / conf["report"]).read_text()) if conf.get("report") else {}
    c.add("grid", "confirmation validated every spectrum",
          rep.get("passed") is True and rep.get("validated") == rep.get("attempted"),
          f"validated {rep.get('validated')}/{rep.get('attempted')}")
    return g


def check_samples(c, out, atol):
    path = out / "samples.xml"
    if not c.add("samples", "samples.xml present", path.is_file()):
        return
    x = path.read_text()
    suite = re.search(r'<testsuite [^>]*', x).group(0)
    attr = dict(re.findall(r'(\w+)="([^"]*)"', suite))
    c.add("samples", "all tests passed, none skipped",
          int(attr["failures"]) == 0 and int(attr["errors"]) == 0 and int(attr["skipped"]) == 0 and int(attr["tests"]) > 0,
          f"tests={attr['tests']} failures={attr['failures']} errors={attr['errors']} skipped={attr['skipped']}")
    samples = [json.loads(html.unescape(v)) for v in re.findall(r'<property name="sample" value="([^"]*)"', x)]
    worst = max((max(abs(s["torch_batch"] - s["upstream"]), abs(s["torch_single"] - s["upstream"])) for s in samples),
                default=float("inf"))
    devices = set(re.findall(r'<property name="device" value="([^"]*)"', x))
    c.add("samples", "CUDA device recorded", devices == {"cuda"}, str(sorted(devices)))
    c.add("samples", f"every sample within {atol:g} of the reference", samples and worst <= atol,
          f"{len(samples)} samples, max |CUDA - reference| {worst:.3e}")


def check_replay(c, out):
    reports = sorted(out.glob("parity-b*/report.json"))
    c.add("replay", "replay reports present", reports, ", ".join(r.parent.name for r in reports))
    for r in reports:
        d = json.loads(r.read_text())
        c.add("replay", f"{r.parent.name} passed", d.get("passed") is True and len(d.get("targets", [])) > 0,
              f"{len(d.get('targets', []))} targets, device {d.get('device')}")


def check_profiler(c, out, grid):
    diags = (grid or {}).get("diagnostics") or []
    c.add("profiler", "diagnostics recorded", diags, f"{len(diags)} layouts")
    for d in diags:
        name = Path(d["report"]).parent.name
        rep = out / f"{name}-cuda.nsys-rep"
        db = out / f"{name}-cuda.sqlite"
        c.add("profiler", f"{name}: .nsys-rep present and non-empty", rep.is_file() and rep.stat().st_size > 0,
              f"{rep.stat().st_size if rep.is_file() else 0} bytes")
        if not c.add("profiler", f"{name}: .sqlite export present", db.is_file()):
            continue
        con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
        try:
            qc = con.execute("PRAGMA quick_check").fetchone()[0]
            c.add("profiler", f"{name}: sqlite quick_check", qc == "ok", qc)
            kernels = con.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
            copies = dict(con.execute("SELECT copyKind, count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind").fetchall())
            apis = con.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()[0]
        finally:
            con.close()
        c.add("profiler", f"{name}: kernel, HtoD, DtoH and runtime-API activity",
              kernels > 0 and copies.get(1, 0) > 0 and copies.get(2, 0) > 0 and apis > 0,
              f"kernels={kernels} HtoD={copies.get(1, 0)} DtoH={copies.get(2, 0)} runtime_api={apis}")
        summary = out / d["report"]
        ok = summary.is_file()
        detail = ""
        if ok:
            s = json.loads(summary.read_text())
            calls = s.get("worker_totals", {}).get("finder_calls")
            ok = calls == s.get("validated") and s.get("validated", 0) > 0
            detail = f"validated {s.get('validated')}, worker finder_calls {calls}"
        c.add("profiler", f"{name}: profile.json covers every validated spectrum", ok, detail)
        log = out / f"{name}-export.log"
        text = log.read_text(errors="replace") if log.is_file() else ""
        c.add("profiler", f"{name}: export log clean", log.is_file() and "error" not in text.lower(), text.strip()[-200:])


def kit_revision():
    head = (KIT / ".git" / "HEAD").read_text().strip()
    rev = (KIT / ".git" / head[5:]).read_text().strip() if head.startswith("ref: ") else head
    import subprocess
    dirty = subprocess.run(["git", "-C", str(KIT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    return rev + ("+dirty" if dirty else "")


def check_runtime(c, root, job, kind, p):
    rt = root / f"{job}.runtime"
    steps = sorted(q.name for q in rt.glob("step-*")) if rt.is_dir() else []
    srun = [s for s in steps if re.match(r"step-\d+-task-0$", s)]
    batch = [s for s in steps if s.startswith("step-batch")]
    if kind == "smoke":
        c.add("runtime", "records for the batch step and the srun steps (kit wrapper)", bool(batch and srun), ", ".join(steps))
        work = batch + srun
    else:
        c.add("runtime", "record for the srun step that ran the frozen a100_grid", bool(srun), ", ".join(steps))
        work = srun
    venv_python = str(Path(p["WRITE_ROOT_HOME"]) / "envs")
    for s in work:
        env = {}
        envf = rt / s / "env.txt"
        if envf.is_file():
            for line in envf.read_text(errors="replace").splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    env[k] = v
        pj = rt / s / "python.json"
        exe = json.loads(pj.read_text()).get("executable", "") if pj.is_file() else ""
        first = env.get("PYTHONPATH", "").split(":")[0]
        ok = env.get("SCRATCH") == p["PSCRATCH_RUN_ROOT"] and env.get("SLURM_JOB_ID") == str(job)
        what = "SCRATCH and job id"
        if s in srun:
            ok = ok and exe.startswith(venv_python) and bool(first) and \
                Path(first).resolve() == (Path(p["FINDER_CHECKOUT"]) / "src").resolve()
            what = "SCRATCH, job id, python and Finder path"
        c.add("runtime", f"{s}: in-job {what} resolved as intended", ok,
              f"SCRATCH={env.get('SCRATCH')} job={env.get('SLURM_JOB_ID')} python={exe} PYTHONPATH[0]={first}")
    worst, n = 0.0, 0
    for pj in rt.glob("step-*/python.json"):
        d = json.loads(pj.read_text())
        for dev in d.get("cuda_devices", []):
            n += 1
            worst = max(worst, abs(dev.get("fp64_matmul_max_rel_diff_vs_numpy", 1.0)))
    c.add("runtime", "FP64 matmul vs numpy on every recorded GPU", n > 0 and worst < 1e-9, f"{n} device records, max rel {worst:.2e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=("smoke", "a100", "packing"))
    ap.add_argument("--job", required=True)
    ap.add_argument("--dry", action="store_true", help="print the report instead of writing <job>.VERIFY.json")
    args = ap.parse_args(argv)
    p = pins()
    sys.dont_write_bytecode = True
    sys.path.insert(0, p["FINDER_CHECKOUT"])
    from parity.likelihood_tolerances import SAMPLE_LOG_LIKELIHOOD_ATOL

    # a packing run is the frozen A100 script on another grid: same records, its own archive
    root = Path(p[{"smoke": "SMOKE_ARCHIVE", "a100": "A100_ARCHIVE", "packing": "PACKING_ARCHIVE"}[args.kind]]) / "gp-dla-a100"
    out = root / args.job
    c = Checks()
    check_integrity(c, root, args.job)
    check_revision(c, root, args.job, p)
    grid = check_grid(c, out)
    check_samples(c, out, SAMPLE_LOG_LIKELIHOOD_ATOL)
    check_replay(c, out)
    check_profiler(c, out, grid)
    check_runtime(c, root, args.job, args.kind, p)
    if args.kind == "smoke":
        ex = root / f"{args.job}.kit" / "exit.txt"
        text = ex.read_text() if ex.is_file() else ""
        c.add("smoke", "kit wrapper rc_grid=0", "rc_grid=0" in text.split(), text.replace("\n", " "))
    report = {"job": args.job, "kind": args.kind, "passed": c.passed,
              "n_checks": len(c.items), "n_failed": sum(not i["ok"] for i in c.items), "checks": c.items}
    text = json.dumps(report, indent=2) + "\n"
    if args.dry:
        print(text)
    else:
        dest, n = root / f"{args.job}.VERIFY.json", 1
        while dest.exists():
            n += 1
            dest = root / f"{args.job}.VERIFY.{n}.json"
        report["kit_revision"] = kit_revision()
        report["supersedes"] = [q.name for q in sorted(root.glob(f"{args.job}.VERIFY*.json"))]
        text = json.dumps(report, indent=2) + "\n"
        dest.write_text(text)
        dest.chmod(0o440)
    for i in c.items:
        print(f"{'PASS' if i['ok'] else 'FAIL'}  [{i['group']}] {i['check']}  {i['detail'][:140]}")
    print(f"{'VERIFIED' if c.passed else 'NOT VERIFIED'}: {report['n_checks'] - report['n_failed']}/{report['n_checks']} checks")
    return 0 if c.passed else 1


if __name__ == "__main__":
    sys.exit(main())
