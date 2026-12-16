## Torch Voigt, third round: CPU kernel retuned under full-node load (`102e7f0`); on a packed CPU the NumPy Voigt stays faster end to end; 32 mock files reproduce the NumPy-Voigt run on every rung at twice the rate

**Result in one line** The torch Voigt is for CUDA. On an A100 node it now reaches 47,000 to 49,000 validated spectra per node-hour on the frozen benchmark and reproduces 32,888 mock sightlines to 2e-12 in half the time. On a CPU node with one worker per core it is still slower than the NumPy Voigt end to end (0.82 of its rate), although the retuned kernel alone is 1.17 times faster under the same load. The option's documentation now says so.

Commits since the previous comment: `89952a7` (the kernel timing can override the CPU absorbers per call), `102e7f0` (the constant goes from 64 to 16), `76f7d5f` (documentation of where the backend belongs). 68 tests pass on CPU and CUDA; the frozen replay is unchanged (max abs Δ log evidence 7.96e-12, posteriors 4.2e-13).

Jobs: 63329693 (0.2158 GPU node-hours), 63330675 (0.1056), 63330684 (0.4311). Each ran the two gates first (device tests, frozen replay at batch 256) and passed. Voigt pool used: 1.65 of 4.0 node-hours.

### 1. Kernel under full-node load (the measurement promised in the previous comment)

`parity/voigt_benchmark.py` in 64 simultaneous single-thread copies on the 64 cores of the GPU node's host CPU (EPYC 7763), FP64, identical inputs for both backends, 512 profiles per target on the 8 representative targets, one round per value of the CPU kernel's absorbers per call. NumPy was timed in every round under the same load. Microseconds per profile, median over copies and targets (10th to 90th percentile):

| Absorbers per call | NumPy | Torch CPU | NumPy / Torch |
|---:|---:|---:|---:|
| 1 | 341 (246 to 383) | 753 (657 to 795) | 0.45 |
| 4 | 335 (236 to 396) | 353 (271 to 395) | 0.95 |
| **16** | 362 (256 to 407) | **308** (183 to 540) | **1.17** |
| 64 (previous value) | 337 (240 to 372) | 735 (200 to 1,558) | 0.46 |
| 256 | 341 (245 to 377) | 3,568 (1,227 to 4,271) | 0.10 |

Maximum absolute difference from NumPy in every copy: 1.2e-14.

Reading:

- The single-process optimum (64 absorbers per call, 166 µs) was the wrong choice for production. The kernel's intermediates are about 90 kB per absorber, and with every core busy each worker has only its share of the cache: at 64 per call the kernel is 4.4 times slower than alone, at 256 it is 16 times slower (221 µs alone).
- 16 per call is the best of the values tried and costs a single process little (about 180 µs against 166).
- NumPy also slows under load, from 280 to about 340 µs.

### 2. End to end on the packed host CPU (64 workers, Torch CPU likelihood, batch 128, 256 spectra)

| Voigt | Absorbers per call | Validated spectra per node-hour (timed) | Relative to NumPy Voigt |
|---|---:|---:|---:|
| NumPy | n/a | 11,570 (12,526 in job 63325250) | 1 |
| Torch | 64 | 4,929 (job 63325250) | 0.39 |
| Torch | 16 | 9,471 | 0.82 |

All 256 of 256 validated and placement passed in both cells.

The retuning recovers most of the loss but not all of it, and the kernel timing above does not explain the remainder. I have not measured where it goes. Candidates, untested: the gather and product of whole sample-by-pixel profile arrays that follow the kernel in the torch path, and the NumPy path's cache of partner profiles across batches. I stopped here because the decision does not depend on it: **the CPU backend should keep the NumPy Voigt**, and `Config.voigt_backend`'s documentation now states that with the measured figure. If the long-term CPU backend is to gain from a batched Voigt, that is a separate piece of work with its own profile, and I would not start it without your go-ahead.

### 3. The three backends side by side (requested: NumPy CPU, Torch CPU, Torch CUDA; identical FP64 inputs)

Kernel, microseconds per profile:

| | One process alone | 64 processes on 64 cores |
|---|---:|---:|
| NumPy | 280 | 340 |
| Torch CPU, 16 per call | about 180 (1.6 times NumPy) | 308 (1.17 times NumPy) |
| Torch CUDA, batch 256 / 1024 / 4096 | 9.0 / 8.0 / 7.5 (31 to 37 times NumPy) | not applicable |

End to end, validated spectra per node-hour on the frozen 8-target benchmark:

| Node | Likelihood | Voigt | Layout | Per node-hour (timed) |
|---|---|---|---|---:|
| CPU node, 128 cores | scalar (NumPy CPU) | NumPy | 128 workers | 19,345 |
| CPU node, 128 cores | Torch CPU | NumPy | 128 workers, batch 128 | 32,746 and 38,030 |
| GPU node host, 64 cores | Torch CPU | NumPy | 64 workers, batch 128 | 11,570 and 12,526 |
| GPU node host, 64 cores | Torch CPU | Torch | 64 workers, batch 128 | 9,471 |
| A100 node | Torch CUDA | NumPy | 12 per GPU, batch 256 | 10,681 |
| A100 node | Torch CUDA | Torch | 4 per GPU, batch 256 | 39,474 |
| A100 node | Torch CUDA | Torch | 4 per GPU, batch 1024 | 46,896 |
| A100 node | Torch CUDA | Torch | 4 per GPU, batch 2048 | 48,726 |

The two new A100 cells (job 63329693) validated 1,024 of 1,024 with placement passed. The torch-Voigt CPU row was not run on a 128-core CPU node; the 64-core host is the same CPU model. One worker end to end is in the previous comment (5.54 s per spectrum with the torch Voigt on CPU at 64 per call, not re-measured at 16; 0.27 to 0.37 s on CUDA).

### 4. The 32 mock files of stage M2 with the torch Voigt (job 63330684)

Same files, seed and layout (12 workers per GPU, batch 256) as the qualified NumPy-Voigt run of stage M2 (job 63325405, frozen `963b4fd`), from this branch at `102e7f0`:

| | NumPy Voigt (`963b4fd`) | Torch Voigt (`102e7f0`) |
|---|---:|---:|
| Sightlines | 32,888 | 32,888 |
| Run step | 3,011 s | 1,511 s |
| Sightlines per charged node-hour | 38,790 | 76,290 |
| GPU utilisation, mean | 8% | 86% |
| Peak GPU memory | 6.9 GiB | 17.7 GiB |

`kit/compare_mock_runs.py`, every rung gated at the frozen tolerances: **PASS**. Maximum absolute Δ log evidence by rung (null, M1 to M4): 0, 9.1e-13, 1.8e-12, 1.8e-12, 9.1e-13. Posteriors 2.1e-13. Same rungs evaluated, same selected model and equal catalogue rows (1.1e-13) on all 32,888 sightlines.

The gain on the mock mix (2.0 times) is smaller than on the frozen benchmark (3.7 to 4.6 times). Seven in ten mock sightlines stop after one absorber, where there is no partner profile to build, and at 12 workers per GPU the cards are saturated. Fewer workers with larger batches won on the benchmark; that layout has not been tried on mock files.

### Reproduce

```bash
git checkout 76f7d5f
PYTHONPATH=src:. python -m pytest tests/test_torch_voigt.py -q
# kernel under load: N copies at once, one value of the constant per round
for i in $(seq 64); do
  PYTHONPATH=src:. OMP_NUM_THREADS=1 python -m parity.voigt_benchmark --devices cpu --samples 512 \
      --batch-sizes 256 --repeats 3 --cpu-absorbers-per-call 16 --out out/p$i &
done; wait
# end to end on the host CPU
PYTHONPATH=src:. python -m parity.public_desi_benchmark --whole-node --backend torch-cpu --workers 64 \
    --batch-size 128 --repeats 32 --voigt-backend torch --out out/cpu-torch
```

The job script is `launch_kit/slurm/voigt_a100.sbatch` (modes `packed` and `host`) in draft PR #10.

### Open

1. Where the remaining end-to-end loss on a packed CPU comes from (not needed for the GPU production path).
2. The best A100 layout on the mock mix with the torch Voigt (workers per GPU and batch).
3. Whether mock production should use the torch Voigt. The numerical case is made on 32,888 sightlines; it would halve the GPU cost of a full mock. That is your decision, together with the stage M2 results reported on PR #4.

No merge requested.
