## Torch Voigt, second round: builder revised (`4923217`), node throughput 3.7 to 4.2 times the NumPy-Voigt A100 node, mock files reproduce to 5e-13; on a fully packed CPU it is slower than NumPy

**Result in one line** With the torch Voigt one A100 node validates 35,000 to 44,000 spectra per node-hour on the frozen benchmark (10,681 with the NumPy Voigt), which is now level with the best CPU node (38,030). The four mock files of stage M1 come out equal to the qualified NumPy-Voigt run on every rung. For the CPU backend the picture is mixed: one worker is 1.39 times faster with the torch Voigt, but 64 workers on 64 cores are 2.5 times **slower**.

### What changed since the previous comment (`84eb17f` → `4923217`)

- **Each distinct absorber of a batch is built once and gathered.** I measured the cause I proposed: on the 8 representative targets the first version built 282,940 profiles where 180,565 were distinct within their batch (ratio 1.5 at two absorbers, 2.2 at three, 2.7 at four). The NumPy path caches partner profiles for the same reason.
- **On the CPU the kernel is called for 64 absorbers at a time**, whatever the likelihood batch.
- The batched-profile test now uses repeated partners and more than one CPU call. 68 tests pass on CPU and on CUDA; the frozen replay is unchanged (max abs Δ log evidence 7.96e-12).
- **Tried and dropped:** a shorter asymptotic series for the far wings (7 terms beyond |x| = 32, where it is accurate to 3e-16 against 50-digit arithmetic). On CPU it made the Faddeeva evaluation slower (17.4 against 13.8 ms for 64 absorbers), because the second masked gather costs more than the saved Horner steps. Not in the branch.

Jobs: 63325253 (single worker, 0.2297 GPU node-hours) and 63325250 (whole node, 0.3831). Both passed the two gates first (68 device tests; frozen replay at batch 256). Voigt pool used so far: 0.90 of 4.0 node-hours.

### One worker, end to end (8 representative DR1 targets, same node, `Finder.run` per spectrum)

| Likelihood | Voigt | Batch | s per spectrum | Speed-up over scalar + NumPy | Over the same likelihood with NumPy Voigt | Previous builder |
|---|---|---:|---:|---:|---:|---:|
| scalar (NumPy CPU) | NumPy | n/a | 14.40 | 1 | n/a | 14.41 |
| Torch CPU | NumPy | 128 | 7.72 | 1.86 | 1 | 7.83 |
| Torch CPU | Torch | 128 | 5.54 | 2.60 | 1.39 | (batch 64) 8.79 |
| Torch CPU | Torch | 256 | 6.02 | 2.39 | 1.28 | 11.37 |
| Torch CUDA | NumPy | 256 | 6.08 | 2.37 | 1 | 6.12 |
| Torch CUDA | Torch | 256 | 0.368 | 39.2 | 16.5 | 0.452 |
| Torch CUDA | Torch | 1024 | 0.312 | 46.1 | 19.5 | 0.406 |
| Torch CUDA | Torch | 4096 | 0.274 | 52.6 | 22.2 | 0.369 |

Kernel level, torch CPU, 1 thread: 177, 168, 163, 171, 170 µs per profile at batch 16, 64, 256, 1024, 4096 (NumPy 280), so 1.6 to 1.7 times NumPy at every batch size now. CUDA is unchanged (9.0, 8.0, 7.5 µs at 256, 1024, 4096).

### Whole node, frozen throughput protocol (every completion validated against gold, one FITS written and read back per spectrum)

1,024 spectra per A100 cell; all validated, worker placement passed in every cell.

| Backend | Workers | Batch | Validated spectra per node-hour (timed) | Including start-up | Mean GPU utilisation | Peak GPU memory |
|---|---:|---:|---:|---:|---:|---:|
| A100 + NumPy Voigt (PR #4, job 63318016) | 12 per GPU | 256 | 10,681 | 8,873 | 4% | 6.9 GiB |
| A100 + Torch Voigt | 4 per GPU | 256 | 39,474 | 28,335 | 73% | 4.3 GiB |
| A100 + Torch Voigt | 8 per GPU | 256 | 39,033 | 27,970 | 77% | 8.6 GiB |
| A100 + Torch Voigt | 12 per GPU | 256 | 36,298 | 28,555 | 68% | 12.5 GiB |
| A100 + Torch Voigt | 16 per GPU | 256 | 35,448 | 27,490 | 71% | 16.4 GiB |
| A100 + Torch Voigt | 8 per GPU | 1024 | 44,480 | 27,759 | 63% | 17.8 GiB |
| CPU node, Torch CPU + NumPy Voigt (PR #4, job 63260307) | 128 | 128 | 38,030 | 35,828 | n/a | n/a |

- The GPUs now do the work (utilisation 63 to 77%, from 4%), and four workers per GPU are enough; more workers add memory, not throughput.
- "Including start-up" is dominated by a start-up of about 35 s on a run of about 95 s. It amortizes in a production job, so the timed column is the one to project from.
- GPU node against the best CPU node: 1.04 (batch 256) to 1.17 (batch 1024), from 0.28.

### The mock files of stage M1 with the torch Voigt

Same four files, seed 0, 12 workers per GPU, batch 256, through the kit's mock runner; compared with `kit/compare_mock_runs.py` at the frozen tolerances, every rung gated.

| Mock | Sightlines | Against | Max abs Δ log evidence, any rung | Max abs Δ posterior | Selected model or rows differ | Verdict |
|---|---:|---|---:|---:|---:|---|
| v3.0.6 mock 0 | 479 | A100 + NumPy Voigt | 4.5e-13 | 1.1e-13 | 0 | PASS |
| v3.0.6 mock 0 | 479 | scalar CPU + NumPy Voigt | 8.2e-12 | 1.7e-13 | 0 | PASS |
| v2.8.5 mock 1 | 199 | A100 + NumPy Voigt | 4.5e-13 | 3.4e-14 | 0 | PASS |
| v2.8.5 mock 1 | 199 | scalar CPU + NumPy Voigt | 1.7e-12 | 1.5e-13 | 0 | PASS |

Scoring time of the second file of each mock, after worker start-up: 8.2 s for 244 spectra (32.3 s with the NumPy Voigt) and 3.2 s for 85 (24.9 s). That is two small files, not a rate.

### CPU: faster alone, slower when the node is full (the answer to the CPU-backend question so far)

Host CPU of the GPU node (EPYC 7763, 64 cores), Torch CPU likelihood, 64 workers, one thread each, batch 128, 256 spectra, frozen protocol:

| Voigt | Validated spectra per node-hour (timed) | Ratio |
|---|---:|---:|
| NumPy | 12,526 | 1 |
| Torch | 4,929 | 0.39 |

One worker alone is 1.39 times faster with the torch Voigt; 64 at once are 2.5 times slower. My reading, not yet tested: the batched kernel streams intermediate arrays of several megabytes per call (64 absorbers × 3 lines × about 1,900 pixels × 16 bytes), which is fine with a whole L3 cache to one process and saturates memory bandwidth when every core does it, while the NumPy path works on 91 kB per profile and stays in each core's L2. The choice of 64 absorbers per call was made from the single-process kernel timing, which is the wrong measurement for a packed node.

**Consequence today:** for CPU production keep `voigt_backend="numpy"`. The torch Voigt is a GPU feature until the next measurement says otherwise.

**Next measurement (small, CPU node):** the kernel timing run in as many simultaneous processes as cores, over absorbers per call of 1 to 64, against NumPy under the same load. If a small chunk recovers the single-process advantage I will change the constant; if not, the documentation will say that the torch Voigt is not for the CPU backend.

### Limitations

- Benchmark mix: 8 representative DR1 targets repeated 128 times. Mock sightlines are cheaper on average (three in four stop at one absorber); the production rate on mocks will come from a mock run, not from this table.
- The frozen protocol writes and reads back one FITS file per spectrum; at 0.3 s per spectrum that overhead is no longer negligible, so these rates understate a production run that writes one file per healpix pixel.
- Single run per cell; cells ran back to back on one node.

### Commands (checkout at `4923217`, `PYTHONPATH=src:.`)

```bash
python -m parity.public_desi_benchmark --whole-node --backend a100 --workers-per-gpu 4 --batch-size 256 --repeats 128 --voigt-backend torch --out OUT/bench
python -m parity.public_desi_benchmark --whole-node --backend torch-cpu --workers 64 --batch-size 128 --repeats 32 --voigt-backend torch --out OUT/bench-cpu
# kit (local): mock files and their comparison
python kit/run_mock.py --mock KEY --positions A:B --out OUT/mock/KEY --backend a100 --workers-per-gpu 12 --voigt-backend torch --seed 0
python kit/compare_mock_runs.py --a OUT/mock/KEY --b NUMPY_VOIGT_RUN/KEY/seed-0 --out compare.json
```

### Open questions for the PI

1. **Which Voigt backend for the mock pilot (M3) and production?** The frozen `963b4fd` with the NumPy Voigt is what stages M1 and M2 qualify. The torch Voigt reproduces it on 678 mock sightlines and would cut the GPU cost by a factor of roughly 4 to 8 on mock files. I will add a same-files comparison on the 32 M2 files (about 33,000 sightlines) from the Voigt budget so the decision has evidence at that scale.
2. **Further kernel work.** The node is now limited by GPU arithmetic (about 0.3 GPU-seconds per spectrum on the benchmark mix). A larger batch gives 10 to 15%. More would need a cheaper wing series on the device; I have not started that and would only do so if you want more than the present factor.
