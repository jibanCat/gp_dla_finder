# Public DESI DR1 likelihood validation on Apple M5

All three programs reproduced the discrete outcomes on **11/11 sightlines** and the same **16 ordered catalogue rows**. All 33 spectrum-level decisions at the three cuts agreed. The two Finder likelihoods also passed the independent fixed-work check on **240 upstream profiles** each. [Measured Finder implementation](https://github.com/jibanCat/gp_dla_finder/tree/e0e3bba5406e03a4bbc304053ae95efc3ff6e708/src/gp_dla_finder)

This study runs the original DESI-GP, Finder with its default NumPy/SciPy likelihood, and Finder with the opt-in Torch CPU FP64 likelihood on the same observed spectra. The production configuration uses `FILTER=1`, `maxDLAs=4`, the rank-30 phase-2 GP, the DR9 concordance prior, a 50,000-tuple PW14 grid and MT19937 seed 0 per sightline. The public grid is checksummed for both programs. Its byte identity with the historical private LOA grid remains unverified. [Frozen input, configuration and asset manifest](../../../tests/data/desi_dr1_gp/manifest.json) · [Upstream DESI-GP revision](https://github.com/jibanCat/desi_gpy_dla_detection/tree/d5b306e6e2c8d89cdb38a6201b690557f2798f28)

## Individual spectrum decisions

The independent upstream replay uses its native FILTER, model selector and catalogue writer. Each Finder then starts from the same input pixels and seed and runs its own sampling. The three selection cuts below apply to the full-precision probability of at least one absorber. For comparison of all candidates, the diagnostic FITS catalogue is written at a cut of zero. [Validation policy](../../likelihood_tolerances.py) · [Per-target measurements](measurements.json)

| DESI TARGETID | Winning model | Upstream P(absorber) | ≥0.50 | ≥0.90 | ≥0.98 | Catalogue rows |
|---|---|---:|---|---|---|---:|
| 39627616906380652 | M0 | 0.48815 | no | no | no | 0 |
| 39627586921302395 | M1 | 0.87823 | yes | no | no | 1 |
| 39627610912723000 | M1 | 0.99119 | yes | yes | yes | 1 |
| 39627563030546926 | M4 | 1.00000 | yes | yes | yes | 4 |

For the M4 sightline all three catalogues returned absorber redshifts **2.649719, 2.420388, 3.105184, 2.348809** in that row order. The checker compares the unrounded values.

![Four observed DR1 spectra with catalogue redshifts and the independently measured decisions from all three modes.](spectrum-detections.png)

Only the displayed flux is binned. The green line is the upstream GP mean multiplied by the archived transmission at the winning tuple. Dotted lines mark catalogue Lyα centres. The three threshold examples were selected as the closest in a 140-target upstream search. The four-absorber example comes from the eight sightlines chosen independently of their results.

## Fixed work and production parity

The fixed-work test supplies identical upstream pixels, GP arrays, ordered tuples and transmission profiles to both likelihood backends. The end-to-end test separately checks the evaluated rungs, ordered winning tuple, candidate order, selection at all three cuts, and the 17 FITS columns. The frozen absolute limits are `1e-8` for sample log likelihood and `1e-6` for log evidence. For each posterior the allowed error is `1e-10 + 1e-6 × |reference|`. The first differing resampling draw is recorded per target and is diagnostic. [Parity checker](../../likelihood_checks.py)

| Largest absolute difference from upstream | Finder scalar | Torch CPU FP64 |
|---|---:|---:|
| Fixed-work log likelihood | 0 | 7.46 × 10⁻¹¹ |
| End-to-end log evidence | 0 | 7.96 × 10⁻¹² |
| End-to-end model posterior | 1.05 × 10⁻¹³ | 4.16 × 10⁻¹³ |
| End-to-end P(at least one absorber) | 9.09 × 10⁻¹⁴ | 9.09 × 10⁻¹⁴ |
| Sightlines with a resampling divergence | 0/11 | 0/11 |

The production scalar configuration digest is `3d321e4f798c7809`. The explicit Torch CPU run records `torch / cpu / float64 / 128` and digest `353ba1567b5f3738`.

All 89 local backend, catalogue and parity regression tests passed. The three generated controls produced 22 scalar score, index, catalogue and JSON files byte-identical to the pre-feature revision in the same environment. Independently rebuilding the public gold from the old GP also matched the manifest checksums for all 11 `gold.json` and 11 `work.npz` files. [Regression results and scalar file hashes](regression-checks.json) · [Historical scalar snapshot generator](../../scalar_snapshot.py)

## Where the time changes

| Inclusive wall seconds for eight sightlines | Finder scalar | Torch CPU FP64 |
|---|---:|---:|
| Complete `Finder.run` | 48.67 | 11.72 |
| M1 FILTER prefix, `one_absorber_log_evidence` | 12.23 | 2.70 |
| M1 refinement, `_refine_filter_scan` | 12.17 | 2.71 |
| M2–M4, `multi_absorber_rungs` | 24.07 | 6.10 |
| Voigt transmission, 170,383 calls per mode | 8.83 | 8.66 |

The scalar run made 154,130 per-profile absorber likelihood calls in addition to 72 scalar null likelihoods. Torch precomputes the pixel-wise products of GP factor columns once per scoring pass. It then forms many weighted Gram matrices together and applies batched rank-30 Cholesky factorizations and triangular solves. It scored the absorber profiles in 1,220 batches, spending 2.33 s in the batched score function. Both modes made 72 scalar null calls. The same CPU Voigt work takes about three quarters of the Torch `Finder.run` time on this sample. [Scalar profile scoring](../../../src/gp_dla_finder/gp/evidence.py) · [Torch FP64 kernel](../../../src/gp_dla_finder/gp/_torch_likelihood.py)

![Time in the M1 prefix, M1 refinement and M2–M4 for scalar and Torch CPU.](stage-profile.png)

The timers wrap the production functions on the eight blind sightlines with one worker. Times are inclusive. The three intervals in the plot are distinct ladder phases. The detailed scoring, transmission and linear-algebra timers sit inside those phases and overlap them. A separate instrumented replay of each mode also captures every Python function visible to `cProfile`. The old GP's parent and combined child-process tables are kept separate. [Complete function profiles, gzip-compressed text](function-profile.txt.gz) · [Stage timers and call counts](measurements.json)

In the upstream replay, eight native worker profiles recorded 175,669 calls to `sample_log_likelihood_k_dlas` across the eight spectra. The nested low-rank log-density calculation took 43.575 cumulative seconds and building the absorbed GP took 14.213 seconds. The parent spent 0.486 seconds constructing eight `DLAHolder` objects. Worker and parent times can overlap.

## Worker scaling

The host was an Apple M5 with 10 CPU cores, 10 hardware threads and 16 GiB of memory. The run used macOS 27.0 arm64, Python 3.12.16, NumPy 2.2.6, SciPy 1.17.1, Torch 2.15.0 and Astropy 7.2.4. The protocol records the package versions, thread limits, Finder source tree and execution order.

| Workers | Upstream DESI-GP, spectra/host-hour | Finder scalar, spectra/host-hour | Torch CPU FP64, spectra/host-hour |
|---:|---:|---:|---:|
| 1 | 488 | 561 | 2,178 |
| 2 | 807 | 912 | 3,651 |
| 4 | 1,226 | 1,360 | 4,631 |
| 8 | 1,583 | 1,613 | 5,063 |

All **384/384** timed completions passed their catalogue checks. At eight workers Torch completed **3.14×** as many spectra per host-hour as scalar and **3.20×** as many as the upstream replay. Doubling Torch workers from four to eight increased throughput by **9.3%** in this workload. The two observations spanned 4,444–4,834 spectra/host-hour at four workers and 4,978–5,151 at eight. These are two-trial ranges.

![Measured throughput and speedup at 1, 2, 4 and 8 workers for all three modes.](worker-scaling.png)

All rates use the same eight blind targets twice per trial. Each point pools completed spectra divided by total elapsed wall time across two trials. The second trial reverses the first trial's run order. Whiskers show the two observations, and speedup uses each mode's own one-worker baseline. Each worker uses a single BLAS thread and each Torch worker uses a single intra-op thread. Native DESI-GP parallelizes likelihood samples within one spectrum at a time. Both Finder modes distribute complete spectra across persistent worker processes.

The wall clock includes local input reads, model and worker initialization, the full early-stopping ladder and catalogue I/O. The old-GP replay constructs a holder and native model/grid HDF5 inputs per target and produces its processed HDF5. It uses the upstream Python Voigt implementation with the production DESI seven-tap coefficients. Finder uses its NumPy Voigt, reuses its model per worker and reads back its legacy FITS output. These setup and I/O costs are part of the observed rates. Download, fixture generation, post-run parity assertions and profiling are outside the scaling clock. Longer groups, holder reuse and a compiled upstream Voigt implementation can change the ranking in a deployed survey pipeline.

## Merge decision and reproduction

The PR stays in draft under PI decision A. The outstanding acceptance runs are fixed-work and end-to-end parity on an actual A100 and measured completed spectra per exclusively allocated Perlmutter node-hour. Compare scalar and Torch CPU at the same 128 and 256 worker settings on a CPU node, then measure one worker per device on a four-A100 GPU node with the same target mix. The measurements here use the M5 CPU. [A100 parity command](../../README.md#public-desi-golden-test) · [Whole-node benchmarks](../../README.md#completed-spectra-per-node-hour) · [Perlmutter node specifications](https://docs.nersc.gov/systems/perlmutter/architecture/#node-specifications)

From a checkout with the optional test, DESI, plotting and Torch dependencies installed, prepare a pinned upstream checkout and the two upstream prior files. The public regeneration command produces the directory accepted by `--prior-dir`. The run checks both prior checksums. [Upstream checkout and regeneration](../../README.md#rebuild-the-gold-with-the-old-gp)

```sh
export GP_DLA_FINDER_REFERENCE="$PWD/build/desi-reference"
python -m parity.reports.dr1_cpu.measure --prior-dir build/dr1-regenerated --out build/dr1-review
python -m parity.reports.dr1_cpu.collect --run build/dr1-review --out build/dr1-review/measurements.json --function-profile build/dr1-review/function-profile.txt.gz --host-label "Apple M5"
python -m parity.reports.dr1_cpu.figures --data build/dr1-review/measurements.json --out build/dr1-review/figures
```

Set `--host-label` to the measured CPU model when repeating the study on another machine.
