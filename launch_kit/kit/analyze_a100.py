"""Performance and agreement analysis of a verified A100 run against the CPU baseline.

    python -B kit/analyze_a100.py --a100 JOB --cpu JOB --stage-smoke JOB --out DIR

Reads only the verified CFS archives (A100 run, CPU baseline, and the smoke run whose kit stage
profile gives a one-worker A100 stage breakdown). Writes DIR/analysis.json and DIR/analysis.md.

  agreement    per replay batch size: fixed-work likelihood deltas, max |delta log Z|, max |delta
               posterior|, selected-model agreement, first resampling divergence; any Bayes factor
               between two models then differs by at most 2 * max |delta log Z|
  throughput   every grid cell and trial (validated spectra per node-hour), the confirmation, and the
               CPU node's rates on the same frozen workload and science configuration
  utilisation  mean sampled GPU utilisation and peak sampled device memory per cell (nvidia-smi)
  batching     rate against batch size at fixed workers, and worker scaling efficiency
               rate(w) / (w * rate(1)) at fixed batch size
  stages       one-worker stage times, CPU scalar vs CPU Torch vs A100, per spectrum: where the
               time goes and what the GPU accelerates
  profiles     per diagnostics layout: Voigt share of Finder time, host-device copy volume and time
               against Finder time, synchronisation, peak CUDA and host memory per worker
Nothing here changes a numerical approximation: every backend runs the same configuration except
the likelihood backend, device and batch size (checked from the config digests).
"""

import argparse
import json
import statistics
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


def load(path):
    return json.loads(Path(path).read_text())


def agreement(run):
    out = {}
    for rep in sorted(run.glob("parity-b*/report.json")):
        r = load(rep)
        fw = [t["fixed_work"]["max_abs_delta"] for t in r["targets"]]
        ee = [t["end_to_end"] for t in r["targets"]]
        lz = [e["max_abs_delta"]["log_evidence"] for e in ee]
        po = [e["max_abs_delta"]["posterior"] for e in ee]
        out[rep.parent.name] = {
            "targets": len(r["targets"]), "passed": r["passed"], "device": r.get("device"),
            "max_fixed_work_delta": max(fw), "max_abs_delta_log_evidence": max(lz),
            "max_abs_delta_posterior": max(po), "bayes_factor_bound_nat": 2 * max(lz),
            "selected_model_mismatches": sum(len(e["mismatches"]) for e in ee),
            "first_resampling_divergence": [e["first_resampling_divergence"] for e in ee if e["first_resampling_divergence"]],
            "selected_models": [e["spectrum"]["selected_model"] for e in ee],
        }
    return out


def gpu_stats(gpu):
    utils = [v["mean_utilization_pct"] for v in gpu.values()]
    return {"mean_util_pct": statistics.mean(utils), "max_gpu_mean_util_pct": max(utils),
            "peak_sampled_used_mib": max(v["peak_sampled_used_mib"] for v in gpu.values())}


def throughput(grid):
    cells = []
    for cell in grid["cells"]:
        trials = cell["trials"]
        rates = [t["validated_spectra_per_node_hour"] for t in trials]
        g = [gpu_stats(t["gpu"]) for t in trials]
        cells.append({"workers_per_gpu": cell["workers_per_gpu"], "batch_size": cell["batch_size"],
                      "rates": rates, "mean_rate": statistics.mean(rates),
                      "spread_pct": 100 * (max(rates) - min(rates)) / statistics.mean(rates),
                      "mean_util_pct": statistics.mean(x["mean_util_pct"] for x in g),
                      "peak_sampled_used_mib": max(x["peak_sampled_used_mib"] for x in g),
                      "validated": [t["validated_spectra"] for t in trials]})
    conf = grid["confirmation"]
    return cells, {"workers_per_gpu": conf["workers_per_gpu"], "batch_size": conf["batch_size"],
                   "validated": conf["validated_spectra"], "rate": conf["validated_spectra_per_node_hour"],
                   "rate_incl_startup": conf["validated_spectra"] * 3600 / conf["invocation_seconds"],
                   **gpu_stats(conf["gpu"])}


def batching(cells):
    by = {(c["workers_per_gpu"], c["batch_size"]): c["mean_rate"] for c in cells}
    ws = sorted({w for w, _ in by}); bs = sorted({b for _, b in by})
    vs_batch = {w: {b: by[(w, b)] / by[(w, bs[0])] for b in bs} for w in ws}
    scaling = {b: {w: by[(w, b)] / (w * by[(ws[0], b)]) for w in ws} for b in bs}
    return {"rate_relative_to_smallest_batch": vs_batch, "worker_scaling_efficiency": scaling}


def stages(cpu_run, smoke_kit):
    out = {}
    for name, path in (("cpu-scalar", cpu_run / "stage-scalar"), ("cpu-torch", cpu_run / "stage-torch-cpu"),
                       ("a100-b128", smoke_kit / "stage-a100-b128")):
        st, b = load(path / "stages.json"), load(path / "benchmark.json")
        st = st["stages"] if isinstance(st.get("stages"), dict) else st  # kit stage_profile wraps; frozen profiler does not
        n = b["validated"]
        per = {k: v["nanoseconds"] / 1e9 / n for k, v in st.items()}
        out[name] = {"spectra": n, "workers": b["workers"], "config_digest": b["config_digest"],
                     "seconds_per_spectrum": per,
                     # likelihood work comparable across backends: profile scoring minus the Voigt profiles it calls
                     "likelihood_s": per["_score_profiles"] - per["voigt_absorption"], "voigt_s": per["voigt_absorption"],
                     "total_s": per["run"]}
    for name in ("cpu-scalar", "cpu-torch"):
        out[f"speedup_vs_{name}"] = {
            "end_to_end": out[name]["total_s"] / out["a100-b128"]["total_s"],
            "likelihood": out[name]["likelihood_s"] / out["a100-b128"]["likelihood_s"],
            "voigt": out[name]["voigt_s"] / out["a100-b128"]["voigt_s"],
        }
    return out


def profiles(run, grid):
    out = {}
    for d in grid["diagnostics"]:
        p = load(run / d["report"])
        wt = p["worker_totals"]
        finder = wt["finder_wall_ns"]
        copies = {c["direction"]: c for c in p["device_copies"]}
        apis = {a["name"].split("_v")[0]: a for a in p["host_sync_and_copy_apis"]}
        h2d, d2h = copies.get("HtoD", {}), copies.get("DtoH", {})
        out[f"w{d['workers_per_gpu']}-b{d['batch_size']}"] = {
            "validated": p["validated"], "workers": len(p["workers"]),
            "finder_wall_s_per_spectrum": finder / 1e9 / wt["finder_calls"],
            "voigt_share_of_finder": wt["voigt_wall_ns"] / finder,
            "htod_gb": h2d.get("bytes", 0) / 1e9, "htod_gpu_s": h2d.get("gpu_ns", 0) / 1e9,
            "dtoh_mb": d2h.get("bytes", 0) / 1e6, "dtoh_gpu_s": d2h.get("gpu_ns", 0) / 1e9,
            "copy_gpu_share_of_finder": (h2d.get("gpu_ns", 0) + d2h.get("gpu_ns", 0)) / finder,
            "memcpy_api_host_s": apis.get("cudaMemcpyAsync", {}).get("host_ns", 0) / 1e9,
            "stream_sync_host_s": apis.get("cudaStreamSynchronize", {}).get("host_ns", 0) / 1e9,
            "host_copy_and_sync_share_of_finder": (apis.get("cudaMemcpyAsync", {}).get("host_ns", 0)
                                                   + apis.get("cudaStreamSynchronize", {}).get("host_ns", 0)
                                                   + apis.get("cudaDeviceSynchronize", {}).get("host_ns", 0)) / finder,
            "peak_cuda_allocated_mib_max": max(w["peak_cuda_allocated_bytes"] for w in p["workers"]) / 2**20,
            "peak_cuda_reserved_mib_max": max(w["peak_cuda_reserved_bytes"] for w in p["workers"]) / 2**20,
            "peak_host_rss_mib_max": max(w["peak_cpu_rss_kib_linux"] for w in p["workers"]) / 1024,
        }
    return out


def cpu_rates(cpu_run):
    inv = {}
    tsv = cpu_run / "runs.tsv"
    if tsv.is_file():
        rows = [line.rstrip("\n").split("\t") for line in tsv.read_text().splitlines()]
        head = rows[0]
        for r in rows[1:]:
            d = dict(zip(head, r))
            if d.get("invocation_seconds"):
                inv[d["name"]] = float(d["invocation_seconds"])
    out = {}
    for b in sorted(cpu_run.glob("*/benchmark.json")):
        d = load(b)
        if d["repeats"] > 1:
            name = b.parent.name
            out[name] = {"backend": d["backend"], "workers": d["workers"], "validated": d["validated"],
                         "rate": d["validated_spectra_per_node_hour"], "config_digest": d["config_digest"],
                         "rate_incl_startup": d["validated"] * 3600 / inv[name] if name in inv else None}
    return out


def fmt(x, nd=1):
    return f"{x:,.{nd}f}"


def markdown(a):
    L = ["# A100 qualification: agreement and performance", "",
         f"A100 run {a['a100_job']} (frozen protocol, Finder {a['finder_sha'][:7]}); CPU baseline {a['cpu_job']}; "
         f"one-worker A100 stage profile from smoke {a['stage_smoke_job']}. Same manifest, same 8 targets, same "
         "science configuration (digests differ only in likelihood backend, device, batch size and FP64 dtype).", "",
         "## Agreement with the reference", "",
         "| Replay | Targets | Max fixed-work Δ log L | Max \\|Δ log Z\\| | Max \\|Δ posterior\\| | Bayes-factor bound (nat) | Model mismatches | Divergences |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in a["agreement"].items():
        L.append(f"| {k} | {v['targets']} | {v['max_fixed_work_delta']:.2e} | {v['max_abs_delta_log_evidence']:.2e} | "
                 f"{v['max_abs_delta_posterior']:.2e} | {v['bayes_factor_bound_nat']:.2e} | {v['selected_model_mismatches']} | "
                 f"{len(v['first_resampling_divergence'])} |")
    L += ["", "## Throughput, validated spectra per node-hour", "",
          "| Workers/GPU | Batch | Trial 1 | Trial 2 | Spread | Mean GPU util | Peak device MiB |", "|---|---|---|---|---|---|---|"]
    for c in a["cells"]:
        L.append(f"| {c['workers_per_gpu']} | {c['batch_size']} | {fmt(c['rates'][0],0)} | {fmt(c['rates'][1],0)} | "
                 f"{c['spread_pct']:.1f}% | {c['mean_util_pct']:.1f}% | {c['peak_sampled_used_mib']:,.0f} |")
    cf = a["confirmation"]
    L += ["", f"Confirmation (w{cf['workers_per_gpu']} b{cf['batch_size']}): {cf['validated']} validated, "
          f"**{fmt(cf['rate'],0)}** spectra per GPU node-hour, mean GPU utilisation {cf['mean_util_pct']:.1f}%.", "",
          f"Including worker start-up (whole invocation): {fmt(cf['rate_incl_startup'],0)}.", "",
          "| CPU node run | Backend | Workers | Spectra per CPU node-hour | Including start-up |", "|---|---|---|---|---|"]
    for k, v in a["cpu_rates"].items():
        inc = fmt(v["rate_incl_startup"], 0) if v["rate_incl_startup"] else "n/a"
        L.append(f"| {k} | {v['backend']} | {v['workers']} | {fmt(v['rate'],0)} | {inc} |")
    r = a["node_ratio"]
    L += ["", f"Best GPU node / best CPU node: **{r['gpu_over_cpu']:.3f}** timed ({fmt(r['gpu_rate'],0)} vs {fmt(r['cpu_rate'],0)}); "
          f"**{r['gpu_over_cpu_incl_startup']:.3f}** including start-up ({fmt(r['gpu_rate_incl_startup'],0)} vs {fmt(r['cpu_rate_incl_startup'],0)}). "
          f"Frozen projection: {fmt(a['projection']['projected_gpu_node_hours_for_frozen_target_mix'],1)} GPU node-hours "
          f"for 942,946 spectra against the historical 34 CPU node-hours.", "",
          "## Where one worker's time goes (seconds per spectrum)", "",
          "| Stage | CPU scalar | CPU Torch | A100 b128 |", "|---|---|---|---|"]
    s = a["stages"]
    L.append("| likelihood = _score_profiles − voigt | " + " | ".join(f"{s[n]['likelihood_s']:.3f}" for n in ("cpu-scalar", "cpu-torch", "a100-b128")) + " |")
    for stage in ("run", "voigt_absorption", "score", "multi_absorber_rungs", "one_absorber_log_evidence",
                  "_refine_filter_scan", "fit_tau_0", "write_legacy_catalogue"):
        L.append(f"| {stage} | " + " | ".join(f"{s[n]['seconds_per_spectrum'].get(stage, float('nan')):.3f}"
                                             for n in ("cpu-scalar", "cpu-torch", "a100-b128")) + " |")
    for n in ("cpu-scalar", "cpu-torch"):
        sp = s[f"speedup_vs_{n}"]
        L.append(f"\nA100 speedup over {n}, one worker: likelihood (profile scoring minus Voigt) {sp['likelihood']:.1f}×, "
                 f"Voigt {sp['voigt']:.2f}×, end to end {sp['end_to_end']:.2f}×.")
    L += ["", "## Profiled layouts", "",
          "| Layout | Finder s/spectrum (per worker) | Voigt share | H2D GB | H2D GPU s | Copy share | Host copy+sync share | Peak CUDA alloc MiB | Peak host RSS MiB |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in a["profiles"].items():
        L.append(f"| {k} | {v['finder_wall_s_per_spectrum']:.2f} | {v['voigt_share_of_finder']:.1%} | {v['htod_gb']:.2f} | "
                 f"{v['htod_gpu_s']:.2f} | {v['copy_gpu_share_of_finder']:.2%} | {v['host_copy_and_sync_share_of_finder']:.2%} | "
                 f"{v['peak_cuda_allocated_mib_max']:.0f} | {v['peak_host_rss_mib_max']:.0f} |")
    L += ["", "## Batching", "", "Rate relative to batch 64, by workers per GPU: " +
          "; ".join(f"w{w}: " + ", ".join(f"b{b} {x:.2f}" for b, x in v.items()) for w, v in a["batching"]["rate_relative_to_smallest_batch"].items()),
          "", "Worker scaling efficiency rate(w)/(w·rate(1)), by batch: " +
          "; ".join(f"b{b}: " + ", ".join(f"w{w} {x:.2f}" for w, x in v.items()) for b, v in a["batching"]["worker_scaling_efficiency"].items())]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a100", required=True)
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--stage-smoke", required=True)
    ap.add_argument("--projection", type=Path, help="parity.a100_projection JSON output")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    p = pins()
    run = Path(p["A100_ARCHIVE"]) / "gp-dla-a100" / args.a100
    cpu_run = Path(p["CPU_BASELINE_ROOT"]) / args.cpu
    smoke_kit = Path(p["SMOKE_ARCHIVE"]) / "gp-dla-a100" / f"{args.stage_smoke}.kit"
    for job, root in ((args.a100, run.parent), (args.stage_smoke, smoke_kit.parent)):
        vs = sorted(root.glob(f"{job}.VERIFY*.json"),
                    key=lambda q: int(q.name.split(".")[2]) if q.name.count(".") == 3 else 1)  # VERIFY.json = 1, VERIFY.N.json = N
        if not vs or not load(vs[-1])["passed"]:
            raise SystemExit(f"job {job}: latest verdict is not VERIFIED ({[v.name for v in vs]})")
    grid = load(run / "grid.json")
    cells, conf = throughput(grid)
    cpu = cpu_rates(cpu_run)
    best_cpu = max(v["rate"] for v in cpu.values())
    best_cpu_inc = max(v["rate_incl_startup"] for v in cpu.values() if v["rate_incl_startup"])
    a = {"a100_job": args.a100, "cpu_job": args.cpu, "stage_smoke_job": args.stage_smoke, "finder_sha": p["FINDER_SHA"],
         "agreement": agreement(run), "cells": cells, "confirmation": conf, "cpu_rates": cpu,
         "node_ratio": {"gpu_rate": conf["rate"], "cpu_rate": best_cpu, "gpu_over_cpu": conf["rate"] / best_cpu,
                        "gpu_rate_incl_startup": conf["rate_incl_startup"], "cpu_rate_incl_startup": best_cpu_inc,
                        "gpu_over_cpu_incl_startup": conf["rate_incl_startup"] / best_cpu_inc},
         "batching": batching(cells), "stages": stages(cpu_run, smoke_kit), "profiles": profiles(run, grid),
         "projection": load(args.projection) if args.projection else {}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(a, indent=1, default=str) + "\n")
    (args.out / "analysis.md").write_text(markdown(a))
    print(markdown(a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
