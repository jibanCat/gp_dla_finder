## Torch Voigt on an A100: gates pass; kernel and single-worker end-to-end timings (job 63322549)

**Result in one line** On one A100 the torch Voigt backend passes the device tests and the frozen 11-target replay, builds profiles 31 to 38 times faster than NumPy, and makes one worker 13.6 to 16.6 times faster end to end. On CPU it is currently **slower** end to end than the NumPy backend (0.69 to 0.89 times), for two identified reasons that are the next thing I am fixing.

**Setup** Branch `claude/torch-voigt-backend` at `84eb17f` (this PR's head). One Perlmutter GPU node (4 × A100-SXM4-40GB, EPYC 7763), debug QOS, 17 min 22 s, 0.2894 of the 4.0 GPU node-hours approved for this track. torch 2.13.0+cu130, float64 everywhere, one BLAS/torch thread, one visible GPU, one worker. Every step exited 0.

### Gates

| Gate | Result |
|---|---|
| `tests/test_torch_voigt.py` with `GPDLA_TEST_DEVICE=cuda` | 68 passed |
| Frozen replay, `--backend a100 --voigt-backend torch`, batch 256 | PASS: max abs Δ log evidence 7.96e-12 (tolerance 1e-6), Δ posterior 4.2e-13 (1e-10), fixed-work per-sample 7.5e-11 (1e-8), no resampling divergence |
| Same, batch 1024 | PASS, identical maxima |

Selected models of the 11 replay targets: 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 4, all equal to gold.

### Kernel level: one profile, identical float64 inputs

`parity/voigt_benchmark.py`: for each of the 8 representative targets, 2,048 (redshift, column density) grid samples of that target's search window; NumPy path is `gp.evidence._absorber_profile` (the per-profile call of the scalar and torch likelihoods), torch path is `prepare_absorber_profiles` called per batch; best of 3 after a warm-up, CUDA synchronized. Spectra have 1,123 to 1,875 likelihood pixels. Maximum absolute difference between any torch and NumPy profile: 1.3e-14.

| Builder | Batch | µs per profile (median of 8 targets) | Speed-up over NumPy (median; min to max) |
|---|---:|---:|---:|
| NumPy CPU | 1 | 282 | 1 |
| Torch CPU | 16 | 180 | 1.52 (1.50 to 1.58) |
| Torch CPU | 64 | 166 | 1.71 (1.58 to 1.82) |
| Torch CPU | 256 | 221 | 1.28 (1.21 to 1.66) |
| Torch CPU | 1024 | 330 | 0.87 (0.84 to 1.01) |
| Torch CPU | 4096 | 348 | 0.81 (0.79 to 0.91) |
| Torch CUDA | 16 | 92 | 3.09 (2.13 to 3.37) |
| Torch CUDA | 64 | 23 | 12.3 (8.6 to 13.4) |
| Torch CUDA | 256 | 8.9 | 31.4 (29.5 to 31.8) |
| Torch CUDA | 1024 | 7.9 | 35.8 (35.4 to 36.3) |
| Torch CUDA | 4096 | 7.5 | 37.9 (37.5 to 39.4) |

On CPU the kernel is fastest near 64 profiles per call and loses to NumPy beyond about 500: the intermediate arrays (batch × padded pixels × lines) leave the cache. The host CPU is the same EPYC 7763 as the CPU nodes.

### End to end: one worker, the 8 representative DR1 targets, science configuration

`Finder.run` wall time summed over the 8 spectra (catalogue writing excluded), from the kit's stage profile, which wraps the frozen replay with timers. All eight rows ran in this job on the same node. Each row validated 8 of 8 spectra against gold.

| Likelihood | Voigt | Batch | `Finder.run`, s per spectrum | Voigt, s (8 spectra) | Scoring, s | Speed-up over scalar + NumPy | Speed-up over same likelihood + NumPy Voigt |
|---|---|---:|---:|---:|---:|---:|---:|
| scalar (NumPy CPU) | NumPy | n/a | 14.41 | 47.6 | (not split) | 1 | n/a |
| Torch CPU | NumPy | 128 | 7.83 | 46.0 | 14.4 | 1.84 | 1 |
| Torch CPU | Torch | 64 | 8.79 | 58.7 | 10.8 | 1.64 | 0.89 |
| Torch CPU | Torch | 256 | 11.37 | 80.3 | 9.8 | 1.27 | 0.69 |
| Torch CUDA | NumPy | 256 | 6.12 | 46.2 | 0.65 | 2.35 | 1 |
| Torch CUDA | Torch | 256 | 0.452 | 2.42 | 0.42 | 31.9 | 13.6 |
| Torch CUDA | Torch | 1024 | 0.406 | 2.09 | 0.31 | 35.5 | 15.1 |
| Torch CUDA | Torch | 4096 | 0.369 | 1.94 | 0.29 | 39.1 | 16.6 |

Work is identical across rows where it can be compared: 170,383 NumPy profile calls in each NumPy row; 614 scored batches at batch 256 with either Voigt backend.

### Reading the numbers

- **CUDA:** the Voigt share of one worker's `Finder.run` falls from 94% (46.2 of 49.0 s) to about 66% (2.42 of 3.61 s at batch 256). On CUDA the Voigt and scoring columns are host time to launch kernels, not device time, so only the `Finder.run` column is an end-to-end measure there.
- **CPU, the unexpected part:** the kernel is 1.7 times faster than NumPy at batch 64, yet the Finder is slower with it. Two causes, both in how the builder is called, not in the arithmetic:
  1. In the M2 to M4 rungs the NumPy path builds each resampled partner profile once and reuses it (`lru_cache` in `multi_absorber_rungs`; resampling repeats the strong partners many times). The torch builder rebuilds every component of every sample, so a rung with k absorbers costs k profiles per sample. The 170,383 NumPy calls are therefore fewer profiles than the torch path builds.
  2. The builder's batch is the likelihood batch times the number of absorbers, which on CPU is past the cache-friendly size (row 4 against row 3).
- **What I will change next (exact, no change of arithmetic):** build each distinct (redshift, column density) pair of a batch once and gather; on CPU, build in chunks of about 64 profiles whatever the likelihood batch. Then re-run this table and the multi-worker node throughput (workers per GPU × batch) that sets the production cost.

### Limitations

- One worker only. Node throughput with several workers per GPU is not measured yet, and with a 16 times faster worker the best packing will differ from the NumPy-Voigt result on PR #4.
- 8 spectra per row; the kernel timing and the stage profile are single runs on one node.
- The stage timers add a small overhead per wrapped call (614 to 2,425 batch calls per row).

### Commands (from the checkout at `84eb17f`, `PYTHONPATH=src:.`)

```bash
GPDLA_TEST_DEVICE=cuda python -m pytest tests/test_torch_voigt.py -q -p no:cacheprovider
python -m parity.public_desi check --backend a100 --batch-size 256 --voigt-backend torch --out OUT/parity-b256
python -m parity.voigt_benchmark --devices cpu cuda --samples 2048 --batch-sizes 16 64 256 1024 4096 --out OUT/kernel
# end-to-end rows: launch kit (local, commit cbade31), one visible GPU
python kit/stage_profile.py --backend a100 --batch-size 256 --voigt-backend torch --out OUT/stage
```

The job script, logs, `voigt_benchmark.json`, the eight `stages.json` and both replay reports are archived on the collaboration filesystem with checksums verified after the copy.
