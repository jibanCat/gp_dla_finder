"""Budget guard and append-only ledger for kit Slurm submissions.

    budget.py check  --kind KIND [--cap H]            # fresh Iris + squeue + sacct; exit 1 if not allowed
    budget.py record --kind K --job JOBID [--cap H]   # after a successful sbatch
    budget.py result --kind K --job JOBID --outcome {PASS,FAIL,INCOMPLETE,CANCELLED} [--resolves JOB] [--note ...]
    budget.py actual --job JOBID                      # measured charge of a terminated job (sacct)
    budget.py auth   --note "..."                     # record a PI authorization change (totals from pins.env)
    budget.py show                                    # ledger plus a per-account summary

Accounting (second PI ruling, 2026-12-15):
  * a TERMINATED job counts its actual chargeable node-hours: sacct ElapsedRaw x NNodes / 3600 x the
    QOS charge factor (1 for the debug and regular QOS this campaign uses; any other QOS is refused);
  * an OUTSTANDING job (pending or running) reserves its full request (its cap) until it terminates;
  * a submission is allowed when used + reserved + this cap <= the authorized total, and a fresh Iris
    read of the personal balance minus queued commitments (squeue nodes x time limit) covers the cap.
Gate order: a smoke may be submitted while every earlier smoke has a recorded non-PASS result and the
count stays within SMOKE_MAX_SUBMISSIONS (pins.env, set by PI approval); the frozen A100 run needs the
latest smoke result to be PASS and may be submitted once. A failed gate is never rewritten: its RESULT
row stays, and a later PASS that resolves it is recorded as a RESOLVED row naming both jobs.
Rows are only ever appended.

Pools (fifth PI ruling, 2026-12-16): each authorization is spent only by its own kinds. The first
campaign's 2.5 GPU node-hours (smoke, a100, packing), the Voigt kernel's (voigt) and the mock
qualification's (mock) are separate GPU pools; every CPU kind draws on the one CPU authorization.
The kinds voigt, mock, voigt-cpu and mock-cpu may be submitted repeatedly; each submission states its
own cap with --cap (nodes x wall time, times the node fraction for a shared-QOS job).
"""

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
COLUMNS = (
    "utc", "event", "kind", "account", "cap_node_hours", "iris_user_remaining",
    "queued_commitments", "campaign_reserved_before", "authorized_total", "decision",
    "job", "note",
)
# Perlmutter QOS charge factors for the QOS this campaign submits to. Anything else is refused
# rather than guessed.
CHARGE_FACTOR = {"debug": 1.0, "regular": 1.0, "shared": 1.0, "gpu_debug": 1.0, "gpu_regular": 1.0,
                 "regular_0": 1.0, "regular_1": 1.0, "gpu_regular_0": 1.0, "gpu_regular_1": 1.0}
TERMINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED",
            "BOOT_FAIL", "DEADLINE")


def pins():
    values = {}
    for line in (KIT / "pins.env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value.strip().strip('"')
    return values


# pool -> (account pin, authorization pin, kinds that spend it)
POOLS = {
    "gpu": ("GPU_ACCOUNT", "GPU_AUTHORIZED_NODE_HOURS", ("smoke", "a100", "packing")),
    "voigt": ("GPU_ACCOUNT", "VOIGT_AUTHORIZED_NODE_HOURS", ("voigt",)),
    "mock": ("GPU_ACCOUNT", "MOCK_AUTHORIZED_NODE_HOURS", ("mock",)),
    "cpu": ("CPU_ACCOUNT", "CPU_AUTHORIZED_NODE_HOURS", ("cpu", "gma1", "voigt-cpu", "mock-cpu")),
}
REPEATABLE = ("voigt", "mock", "voigt-cpu", "mock-cpu")
KINDS = tuple(kind for _, _, kinds in POOLS.values() for kind in kinds)


def pool_of(kind):
    return next(name for name, (_, _, kinds) in POOLS.items() if kind in kinds)


def kind_spec(p, kind, cap=None):
    """(account, cap, authorized total of the kind's pool)."""
    if kind in REPEATABLE:
        account, authorized, _ = POOLS[pool_of(kind)]
        return p[account], cap or 0.0, float(p[authorized])
    if kind == "smoke":
        return p["GPU_ACCOUNT"], float(p["SMOKE_CAP_NODE_HOURS"]), float(p["GPU_AUTHORIZED_NODE_HOURS"])
    if kind == "a100":
        return p["GPU_ACCOUNT"], float(p["A100_CAP_NODE_HOURS"]), float(p["GPU_AUTHORIZED_NODE_HOURS"])
    if kind == "cpu":
        return p["CPU_ACCOUNT"], float(p["CPU_BASELINE_CAP_NODE_HOURS"]), float(p["CPU_AUTHORIZED_NODE_HOURS"])
    if kind == "gma1":
        return p["CPU_ACCOUNT"], float(p["GMA1_CAP_NODE_HOURS"]), float(p["CPU_AUTHORIZED_NODE_HOURS"])
    if kind == "packing":
        return p["GPU_ACCOUNT"], float(p["PACKING_CAP_NODE_HOURS"]), float(p["GPU_AUTHORIZED_NODE_HOURS"])
    raise SystemExit(f"unknown kind {kind}")


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_ledger(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines()[1:]:
        if line.strip():
            rows.append(dict(zip(COLUMNS, line.split("\t"))))
    return rows


def append(path, row):
    new = not path.exists()
    with path.open("a") as fh:
        if new:
            fh.write("\t".join(COLUMNS) + "\n")
        fh.write("\t".join(str(row.get(c, "")).replace("\t", " ") for c in COLUMNS) + "\n")


def iris_remaining(user, account):
    text = subprocess.run(
        ["iris", "user", user], check=True, capture_output=True, text=True, timeout=120
    ).stdout
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] == account and len(parts) >= 3:
            charged, allocated = float(parts[1]), float(parts[2])
            return allocated - charged, text
    raise SystemExit(f"account {account} not found in `iris user {user}` output:\n{text}")


def walltime_hours(limit):
    if limit in ("UNLIMITED", "INVALID", "NOT_SET", ""):
        return None
    days = 0
    if "-" in limit:
        d, limit = limit.split("-", 1)
        days = int(d)
    parts = [int(x) for x in limit.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return days * 24 + h + m / 60 + s / 3600


def queued_commitments(user, account):
    out = subprocess.run(
        ["squeue", "-h", "-u", user, "-o", "%i|%a|%D|%l|%T"],
        check=True, capture_output=True, text=True, timeout=120,
    ).stdout
    total, jobs = 0.0, []
    for line in out.splitlines():
        jid, acct, nodes, limit, state = line.split("|")
        if acct != account:
            continue
        hours = walltime_hours(limit)
        if hours is None:
            raise SystemExit(f"queued job {jid} has no finite time limit; refusing")
        total += int(nodes) * hours
        jobs.append(f"{jid}:{state}:{nodes}x{limit}")
    return total, jobs


def sacct_job(job):
    """(state, chargeable node-hours or None, detail) for one allocation, from sacct."""
    out = subprocess.run(
        ["sacct", "-X", "-n", "-P", "-j", str(job),
         "--format=JobIDRaw,State,ElapsedRaw,NNodes,QOS,Account,AllocCPUS,AllocTRES"],
        check=True, capture_output=True, text=True, timeout=120,
    ).stdout
    for line in out.splitlines():
        jid, state, elapsed, nnodes, qos, account, cpus, tres = line.split("|")
        if jid != str(job):
            continue
        state = state.split()[0]
        if state not in TERMINAL:
            return state, None, f"{state}"
        if qos not in CHARGE_FACTOR:
            raise SystemExit(f"job {job}: QOS {qos!r} has no known charge factor; refusing to guess")
        hours = int(elapsed) * int(nnodes) / 3600.0 * CHARGE_FACTOR[qos]
        detail = f"{state} elapsed={elapsed}s nodes={nnodes} qos={qos} factor={CHARGE_FACTOR[qos]} account={account}"
        if qos == "shared":
            fraction = shared_node_fraction(job, int(cpus), tres)
            hours *= fraction
            detail += f" cpus={cpus} node_fraction={fraction:.4f}"
        return state, hours, detail
    return "UNKNOWN", None, "not in sacct"


def shared_node_fraction(job, cpus, tres):
    """Fraction of a Perlmutter CPU node a shared-QOS job is charged for.

    A shared job is charged for its share of the node: the larger of its hardware threads out of
    256 and its memory out of 512 GB. Memory is read from sacct AllocTRES (``mem=62400M``); a
    missing or unparsable value is refused rather than guessed.
    """
    m = re.search(r"(?:^|,)mem=([0-9.]+)([KMGT])", tres)
    if not m:
        raise SystemExit(f"job {job}: no memory in AllocTRES {tres!r}; refusing to guess the charge")
    mem_gb = float(m.group(1)) * {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}[m.group(2)]
    return max(cpus / 256.0, mem_gb / 512.0)


def actual_rows(rows):
    return {r["job"]: float(r["cap_node_hours"]) for r in rows if r["event"] == "ACTUAL"}


def usage(rows, kinds, ledger, record=True):
    """(used by terminated jobs, reserved by outstanding jobs, per-job lines) for the jobs of the
    given kinds (one pool). Appends ACTUAL rows for jobs that have terminated since the last look."""
    actual = actual_rows(rows)
    used = reserved = 0.0
    lines = []
    for r in rows:
        if r["event"] != "SUBMITTED" or r["kind"] not in kinds:
            continue
        job, cap = r["job"], float(r["cap_node_hours"])
        if job in actual:
            used += actual[job]
            lines.append(f"{job}:{r['kind']}:actual {actual[job]:.4f}")
            continue
        state, hours, detail = sacct_job(job)
        if hours is None:
            reserved += cap
            lines.append(f"{job}:{r['kind']}:{state}:reserved {cap:.4f}")
            continue
        used += hours
        lines.append(f"{job}:{r['kind']}:actual {hours:.4f}")
        if record:
            append(ledger, {"utc": now(), "event": "ACTUAL", "kind": r["kind"], "account": r["account"],
                            "cap_node_hours": f"{hours:.4f}", "decision": state, "job": job, "note": detail})
    return used, reserved, lines


def results(rows, kind):
    return [r for r in rows if r["event"] == "RESULT" and r["kind"] == kind]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("check", "record", "result", "actual", "auth", "show"))
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--cap", type=float, help="node-hours this submission requests (repeatable kinds)")
    ap.add_argument("--job", default="")
    ap.add_argument("--outcome", choices=("PASS", "FAIL", "INCOMPLETE", "CANCELLED"))
    ap.add_argument("--resolves", default="", help="with result --outcome PASS: the failed job this run resolves")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    p = pins()
    ledger = Path(p["LEDGER"])
    rows = read_ledger(ledger)

    if args.action == "show":
        print(ledger.read_text() if ledger.exists() else "(empty ledger)")
        for name, (account, authorized, kinds) in POOLS.items():
            used, reserved, lines = usage(rows, kinds, ledger, record=False)
            auth = float(p[authorized])
            print(f"{name} ({p[account]}): authorized {auth:.4f}  used {used:.4f}  reserved {reserved:.4f}  "
                  f"available {auth - used - reserved:.4f}  [{'; '.join(lines)}]")
        return 0

    if args.action == "auth":
        if not args.note:
            ap.error("--note is required: say what the PI authorized and when")
        append(ledger, {"utc": now(), "event": "AUTH", "decision": "PI",
                        "authorized_total": " ".join(f"{name}={float(p[pin]):.4f}" for name, (_, pin, _) in POOLS.items())
                                            + f" smoke_max={p.get('SMOKE_MAX_SUBMISSIONS', '1')}",
                        "note": args.note})
        print("recorded AUTH")
        return 0

    if args.action == "actual":
        if not re.fullmatch(r"\d+", args.job):
            ap.error("--job must be a numeric Slurm job id")
        if args.job in actual_rows(rows):
            print(f"job {args.job} already has an ACTUAL row")
            return 0
        sub = [r for r in rows if r["event"] == "SUBMITTED" and r["job"] == args.job]
        if not sub:
            raise SystemExit(f"job {args.job} was not submitted through the kit")
        state, hours, detail = sacct_job(args.job)
        if hours is None:
            raise SystemExit(f"job {args.job} has not terminated ({detail})")
        append(ledger, {"utc": now(), "event": "ACTUAL", "kind": sub[0]["kind"], "account": sub[0]["account"],
                        "cap_node_hours": f"{hours:.4f}", "decision": state, "job": args.job, "note": detail})
        print(f"recorded ACTUAL job {args.job}: {hours:.4f} node-hours ({detail})")
        return 0

    if not args.kind:
        ap.error("--kind is required")
    account, cap, authorized = kind_spec(p, args.kind, args.cap)
    kinds = POOLS[pool_of(args.kind)][2]
    if args.action in ("check", "record") and args.kind in REPEATABLE and cap <= 0:
        ap.error(f"kind {args.kind} needs --cap: the node-hours this submission requests")

    if args.action == "record":
        if not re.fullmatch(r"\d+", args.job):
            ap.error("--job must be a numeric Slurm job id")
        used, reserved, _ = usage(rows, kinds, ledger, record=False)
        append(ledger, {"utc": now(), "event": "SUBMITTED", "kind": args.kind, "account": account,
                        "cap_node_hours": f"{cap:.4f}", "authorized_total": f"{authorized:.4f}",
                        "campaign_reserved_before": f"used={used:.4f} reserved={reserved:.4f}",
                        "decision": "submitted", "job": args.job, "note": args.note})
        print(f"recorded SUBMITTED {args.kind} job {args.job} cap {cap:.4f} on {account}")
        return 0

    if args.action == "result":
        if not args.outcome:
            ap.error("--outcome is required")
        if args.resolves and args.outcome != "PASS":
            ap.error("--resolves goes with --outcome PASS only")
        append(ledger, {"utc": now(), "event": "RESULT", "kind": args.kind, "account": account,
                        "decision": args.outcome, "job": args.job, "note": args.note})
        print(f"recorded RESULT {args.kind} job {args.job}: {args.outcome}")
        if args.resolves:
            failed = [r for r in results(rows, args.kind) if r["job"] == args.resolves and r["decision"] != "PASS"]
            if not failed:
                raise SystemExit(f"--resolves {args.resolves}: no failed {args.kind} result recorded for that job")
            append(ledger, {"utc": now(), "event": "RESOLVED", "kind": args.kind, "account": account,
                            "decision": "RESOLVED", "job": args.job,
                            "note": f"{args.kind} gate failure of job {args.resolves} ({failed[-1]['decision']}, "
                                    f"evidence kept) resolved by job {args.job} PASS"})
            print(f"recorded RESOLVED: {args.kind} {args.resolves} -> {args.job}")
        return 0

    # check
    remaining, _ = iris_remaining(p["IRIS_USER"], account)
    queued, jobs = queued_commitments(os.environ.get("USER", p["IRIS_USER"]), account)
    used, reserved, lines = usage(rows, kinds, ledger, record=True)
    rows = read_ledger(ledger)
    reasons = []
    if used + reserved + cap > authorized + 1e-9:
        reasons.append(f"used {used:.4f} + reserved {reserved:.4f} + cap {cap:.4f} > authorized {authorized:.4f}")
    if remaining - queued < cap:
        reasons.append(f"Iris remaining {remaining:.2f} - queued {queued:.4f} < cap {cap:.4f}")
    smoke_subs = [r for r in rows if r["event"] == "SUBMITTED" and r["kind"] == "smoke"]
    smoke_res = results(rows, "smoke")
    if args.kind == "a100":
        if not smoke_res or smoke_res[-1]["decision"] != "PASS":
            reasons.append("the latest smoke result is not PASS (the frozen A100 run is conditional on it)")
        if any(r["event"] == "SUBMITTED" and r["kind"] == "a100" for r in rows):
            reasons.append("a frozen A100 run was already submitted (no retry without PI approval)")
    if args.kind in ("gma1", "packing") and any(r["event"] == "SUBMITTED" and r["kind"] == args.kind for r in rows):
        reasons.append(f"the one PI-approved {args.kind} job was already submitted")
    if args.kind == "smoke":
        limit = int(p.get("SMOKE_MAX_SUBMISSIONS", "1"))
        if len(smoke_subs) >= limit:
            reasons.append(f"{len(smoke_subs)} smoke submissions already, PI-approved maximum {limit}")
        resulted = {r["job"] for r in smoke_res}
        if any(r["job"] not in resulted for r in smoke_subs):
            reasons.append("an earlier smoke run has no recorded result")
        if any(r["decision"] == "PASS" for r in smoke_res):
            reasons.append("a smoke PASS is already recorded; no rerun needed")
    decision = "ALLOW" if not reasons else "DENY"
    append(ledger, {"utc": now(), "event": "CHECK", "kind": args.kind, "account": account,
                    "cap_node_hours": f"{cap:.4f}", "iris_user_remaining": f"{remaining:.2f}",
                    "queued_commitments": f"{queued:.4f}",
                    "campaign_reserved_before": f"used={used:.4f} reserved={reserved:.4f}",
                    "authorized_total": f"{authorized:.4f}", "decision": decision,
                    "note": "; ".join(reasons + [f"jobs: {' '.join(lines)}"] + ([f"queue: {' '.join(jobs)}"] if jobs else []))})
    print(f"{decision}: kind={args.kind} account={account} cap={cap:.4f} iris_remaining={remaining:.2f} "
          f"queued={queued:.4f} used={used:.4f} reserved={reserved:.4f} authorized={authorized:.4f}")
    for r in reasons:
        print(f"  - {r}")
    return 0 if decision == "ALLOW" else 1


if __name__ == "__main__":
    sys.exit(main())
