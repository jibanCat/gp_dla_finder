## Worker-packing benchmark on one A100 node (4–16 workers per GPU): timed results valid, job ended FAILED on its last profiling step

**Status** Packing more workers onto each A100 raises a GPU node from about 6,300 to about 10,200 validated spectra per node-hour (1.6×) and then stops helping: 12 and 16 workers per GPU are equal within the trial scatter. Every timed spectrum validated against the frozen gold results. The job's exit state is **FAILED**, because the second nsys profile (12 workers per GPU) did not pass the harness's worker-placement check. That is a property of the short profiling layout I chose, not a numerical difference; details under "What failed". I did not resubmit.

**What this does and does not show**

- **Shown:** the same frozen Finder (`963b4fd`), science configuration and 8-target workload as the benchmark above, with only the number of persistent workers per GPU changed. No numerical approximation changes: one config digest (`2b3e09a14b00e8a9`) in every cell.
- **Not shown:** why scaling flattens. The profile that would separate host-side Voigt slow-down from GPU context sharing is the step that failed.

### Setup

- **Run:** 2026-12-15, Slurm job 63318016, debug QOS, 1 exclusive GPU node (4 × A100-SXM4-40GB, 1 × AMD EPYC 7763 with 64 cores and 128 threads) for 24 min 28 s = **0.408 node-hours** against a 0.5 node-hour approval.
- **Script:** the frozen `parity/perlmutter_a100.sbatch` unchanged, with other grid arguments (below). One `srun` step, `--cpus-per-task=128 --cpu-bind=cores`, no CUDA MPS.
- **Environment:** as in the benchmark above: Python 3.12, torch 2.13.0+cu130, FP64, batch size 256, thread variables set to 1.
- **Workload per timed cell:** 8 blind DR1 fixture targets × 32 repeats = 256 complete Finder runs, each written through the DESI FITS writer, read back and compared with the stored gold result.
- **Order:** trial 1 ascending in workers, trial 2 in a different order, then an independent confirmation of the fastest layout.
- **Gates before timing:** sample-level likelihood test and the 11-target replay at batch 256 both passed.

### Results

| Workers per GPU (total) | Timed, per node-hour (trial 1 / trial 2 / pooled) | Including start-up (trial 1 / trial 2) | Scaling efficiency vs 4 per GPU | Mean GPU utilisation | Peak memory per GPU |
|---|---|---|---:|---:|---:|
| 4 (16) | 6,108 / 6,502 / 6,299 | 5,202 / 5,664 | 1.00 | 2.2% | 2.3 GiB |
| 8 (32) | 8,744 / 9,370 / 9,046 | 7,406 / 7,817 | 0.72 | 3.5% | 4.6 GiB |
| 12 (48) | 9,761 / 10,746 / 10,230 | 7,987 / 9,296 | 0.54 | 4.4% | 6.9 GiB |
| 16 (64) | 10,029 / 9,788 / 9,907 | 8,393 / 8,100 | 0.39 | 4.5% | 9.2 GiB |

- **Validated:** 256 of 256 in every trial of every layout; no mismatch.
- **Fastest observed:** 12 workers per GPU. **Independent confirmation:** 256/256 validated; 86.3 s pool time, **10,681 per node-hour**; full invocation 103.9 s, **8,873 per node-hour**.
- **Against the earlier 4-per-GPU confirmation** (6,260 timed, 5,425 including start-up): 1.7× timed, 1.6× including start-up.
- **Against the best CPU-node rate on the same workload** (Torch CPU backend: 38,030 timed, 35,828 including start-up): a GPU node is now at **0.28** timed and **0.25** including start-up, up from 0.165 and 0.151.
- **Trial scatter:** the two trials of a layout differ by 2–10%. The difference between 12 and 16 workers per GPU is inside that scatter.

### Where the time goes

- **Worker-seconds per spectrum rise with packing:** about 9.1 at 16 workers, 12.7 at 32, 16.9 at 48 and 23.3 at 64 (workers × pool time / spectra). Each added worker slows the others, so some shared resource is saturated. These figures include worker start-up inside the pool time.
- **The GPUs are still idle:** utilisation is 2–5% and memory at most 9.2 of 40 GiB at 16 workers per GPU. Memory does not limit packing.
- **Profile at 4 workers per GPU** (nsys, 64 spectra): Voigt profiles on the host take 414.4 s of 447.0 s cumulative Finder wall time, **92.7%**, the same share as in the earlier benchmark. Host-to-device copies: 16.9 GB in 6,368 calls and 0.84 s of device time.
- **Reading:** the node is limited by the host CPU work, not by the GPUs. Packing recovers a factor 1.6 and cannot recover more on this node. Moving the Voigt profiles to the device is the remaining lever; that work is a separate track and will be reported separately.

### What failed

- **Step:** the nsys profile at 12 workers per GPU, the last step of the job.
- **Fact:** all 64 profiled spectra completed and validated with no mismatch. The harness also requires every worker to have processed at least one spectrum. Only 46 of the 48 workers did: two workers on the fourth GPU were still starting when the faster ones had taken the remaining jobs.
- **Cause:** I passed `--diagnostic-repeats 8`, which gives 64 jobs for 48 workers. That is the smallest value the script accepts for a 16-per-GPU grid and leaves almost no slack. The timed cells use 256 jobs and passed the same check in all nine runs.
- **Consequence:** there is no profile at the fastest layout, so the Voigt share and copy cost at 12 workers per GPU are not measured. `grid.json` records `passed: false` and `status: awaiting_diagnostics`.
- **Not done:** no resubmission. The profile can be taken with a larger `--diagnostic-repeats` in the next approved A100 job.

### Reproduce

From a clean checkout of `963b4fd`, with `SCRATCH` on a Lustre file system and the environment of the benchmark above:

```bash
sbatch -A <gpu_account> -q debug -t 00:30:00 parity/perlmutter_a100.sbatch \
    --workers-per-gpu 4 8 12 16 --batch-sizes 256 --diagnostic-repeats 8
```

Use `--diagnostic-repeats 32` to avoid the failure described above (the job then needs more than 30 minutes).

### Limitations

- **Short trials.** Each trial is 256 spectra, so at 64 workers each worker handles four spectra and start-up is a visible part of the time. A long production run should sit closer to the timed column than to the start-up column; a pilot will measure it.
- **Workload.** Eight real DR1 targets, repeated. Mock spectra have a different redshift and signal-to-noise mix, so per-node-hour rates for mocks are projections until measured.
- **One node, one day.** No node-to-node or day-to-day variation is measured.
- **Scaling loss not attributed.** See "Not shown" above.
- **Numerics unchanged.** This comment adds no new agreement evidence beyond the replay gate and the per-spectrum validation of each cell.
