# Canonical parity environment — `canonical_reference_v0.1`

Formal **bitwise** equivalence claims between this package and the reference
implementation are made only inside this environment. Everywhere
else, parity is asserted at documented tolerances.

## Honest limitation

**This is not the historical DESI production environment.** No artifact reachable
by this project records the production stack's Python, NumPy, SciPy or BLAS
versions — the archived `BASELINE.env` records filesystem paths and science knobs
only. This image is therefore the *closest verifiable* reference environment, not
a reconstruction, and it is named `canonical_reference_v0.1` rather than anything
implying historical identity. If evidence establishing the production environment
is recovered, this record is superseded and the name changes.

## What is pinned

| item | value |
|---|---|
| base image | `python:3.10.14-slim-bookworm` |
| digest | `sha256:2407c61b1a18067393fecd8a22cf6fceede893b6aaca817bf9fbfe65e33614a3` |
| architecture | `linux/amd64` |
| Python | 3.10.14 |
| NumPy / SciPy | see `requirements.lock` |
| BLAS threading | forced to 1 thread — multi-threaded reductions reorder floating-point summation, which defeats bitwise comparison |
| `PYTHONHASHSEED` | 0 |

## Parity command

```bash
docker build --platform linux/amd64 -f parity/Dockerfile -t gpdlf-parity:v0.1 .
docker run --rm --platform linux/amd64 \
  -v /path/to/desi_gpy_dla_detection:/ref:ro \
  -e GP_DLA_FINDER_REFERENCE=/ref \
  gpdlf-parity:v0.1 \
  python -m pytest -q -m "not slow"
```

Both implementations run inside the image; the reference is mounted read-only.

## Lock generation

The lock covers top-level **and** transitive dependencies with hashes. It was
generated cross-platform — no Linux machine needed — by downloading the
`manylinux2014_x86_64` / `py3-none-any` wheels and hashing them:

```bash
pip download --only-binary=:all: --platform manylinux2014_x86_64 \
    --python-version 310 --implementation cp --dest wheels numpy==2.2.6 scipy==1.15.3
pip download --only-binary=:all: --platform any \
    --python-version 310 --implementation py --dest wheels pytest==8.3.3
for w in wheels/*.whl; do pip hash "$w"; done
```

## Status

**Built and run in CI, not on the development machine** (Docker is unavailable
there). `.github/workflows/parity.yml` has two jobs:

* `container-build` — builds this image and runs the offline suite inside it on
  every push to `main`. This is what makes the environment real rather than
  documented.
* `canonical-parity` — additionally checks out the private reference
  implementation and runs the comparison tests inside the image. It **fails** if
  the reference was unavailable or if no comparison test actually ran, because a
  green job containing no comparison is not a parity result.

The reference is mounted read-only and is never published or bundled by this
repository.

Every parity number reported **before** the first successful `canonical-parity`
run was obtained on macOS/arm64 with Python 3.10.6, NumPy 2.2.6, SciPy 1.15.3, and
is labelled non-canonical. Those are component comparisons, not end-to-end
inference parity.

### A concrete reason this environment matters

While repairing CI, a checksum test failed on Linux and passed on macOS. The cause
was not a flake: `nhi_samples` was being derived at load time as
`10 ** log_nhi_samples`, and float64 `**` goes through the platform `libm` `pow`,
which is not correctly rounded. The same asset therefore produced different last
bits on the two architectures. The fix was to store the array rather than derive
it. Any quantity reaching a bitwise claim through `pow`, `exp` or similar is
exposed to the same effect, which is precisely why formal claims are pinned to one
environment.

## Record to retain per formal parity run

Image digest · architecture · library versions · lock file · reference commit ·
package commit · asset hashes · parity command · full report.

## Public DESI golden test

The fixture contains 11 public DESI DR1 main/dark quasars, their frozen input spectra
and the outputs of the pinned `desi_gpy_dla_detection` pipeline. The old GP set the
expected results before the package backend comparisons. Eight sightlines were
drawn without reference to their output and cover winners M0 through M4. Three
additional targets were selected from 140 upstream runs. Their absorber probabilities
are 0.48815, 0.87823 and 0.99119, closest to the 0.50, 0.90 and 0.98 cuts in
the search pool. The manifest gives the TARGETIDs, coordinates, redrock source files,
SPARCL record IDs, checksums, full configuration and per-target RNG policy.
[Fixture manifest](../tests/data/desi_dr1_gp/manifest.json)

Both programs use FILTER=1, maxDLAs=4, baseline early stopping, the rank-30
phase-2 GP, the DR9 concordance prior, and exactly the same stored 50,000 PW14
tuples. The old GP loads the original prior catalogues and the three QMC arrays
in their upstream HDF5 layout. The new Finder loads the counts-equivalent prior
and the losslessly packaged model and grid. Each sightline starts with MT19937
seed 0. The public grid is reproducible. Identity with the private LOA deployment's
original QMC file remains unverified.

### Individual likelihood samples

Run the scalar and Torch likelihood functions directly on the 240 frozen absorption
profiles from M1 through M4. Each row is identified by TARGETID and its ordered QMC
indices. The test compares the archived old GP log likelihood, a fresh scalar
evaluation, and Torch FP64 scoring the same profile alone and in a batch. All
comparisons use the frozen absolute tolerance of `1e-8`.

```sh
python -m pytest -q parity/test_likelihood_samples.py -o junit_family=legacy --junitxml=build/likelihood-samples.xml
```

The JUnit report retains the four raw scores for every tuple and the Torch version
and device. PR CI runs this test on the declared minimum Torch 2.0.0 and the
current CPU wheel. The current-wheel job also runs the full DESI replay below.

### Replay the spectra

From a repository checkout, run the two independent checks offline with the
following commands. The A100 command checks the actual device name.

```sh
python -m pip install -e '.[dev,desi,plot,torch]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python -m parity.public_desi check --backend scalar --out build/dr1-scalar
python -m parity.public_desi check --backend torch-cpu --out build/dr1-torch
python -m parity.public_desi check --backend a100 --out build/dr1-a100
```

1. **Fixed work.** Each backend scores the same archived flux, GP arrays and FP64
   transmissions for the same ordered tuples. Its raw scores must agree with the
   old likelihood to absolute `1e-8`.
2. **End to end.** A fresh Finder evaluates each sightline using its own scores
   and sampling. The evaluated rungs, winning model, ordered grid indices,
   threshold decisions, catalogue row order, IDs and flags must match. Log
   evidences must agree to absolute `1e-6`, and posteriors to absolute `1e-10`
   plus relative `1e-6`. The runner also checks the screening score, all legacy
   FITS fields and the M1 local widths. It records the first differing resampling
   draw with its rung and zero-based index. A change in the internal trajectory
   can pass when all final checks pass. [Frozen tolerances](likelihood_tolerances.py)

Each invocation writes a per-target FITS catalogue and a machine-readable
`report.json`, and exits unsuccessfully on a failed check. CI also compares
scalar per-rung scores, sampled indices, JSON and both FITS formats byte for
byte with the pre-feature implementation on the three generated PR #3 controls.

### Rebuild the gold with the old GP

This separate command downloads only the selected public spectra and the two
original prior files. It verifies their checksums, runs the old production
selector and catalogue code, and leaves the rebuilt results in a fresh directory.
The input adapter presents the public camera-coadded spectra to the upstream reader.
The reference uses its Python Voigt implementation with its production DESI
seven-tap coefficients. Linux and macOS support the reference worker pool.

```sh
git clone https://github.com/jibanCat/desi_gpy_dla_detection.git build/desi-reference
git -C build/desi-reference checkout --detach d5b306e6e2c8d89cdb38a6201b690557f2798f28
export GP_DLA_FINDER_REFERENCE="$PWD/build/desi-reference"
python -m parity.public_desi regenerate --workers 2 --out build/dr1-regenerated
```

### Completed spectra per node-hour

Use the eight representative sightlines for timing. Run on one exclusively
allocated node with the thread settings above and the same repeat count across
backends. Both worker pools distribute complete spectra. Each GPU worker keeps
one Finder on its assigned A100 and can share that GPU with other workers. The wall clock covers worker and model
initialization, reading verified local spectra, the whole FILTER ladder, FITS
output and readback. The report counts completed spectra and checks the measured
outputs against gold. It excludes downloading the archive, queue time and fixture
generation.

`--whole-node` records the operator's declaration of an exclusive allocation.
For the acceptance measurement, retain the Slurm allocation record with the
benchmark JSON so the node count, allocated resources and exclusivity can be checked.

```sh
python -m parity.public_desi_benchmark --whole-node --backend scalar --workers 128 --repeats 128 --out build/cpu128
python -m parity.public_desi_benchmark --whole-node --backend scalar --workers 256 --repeats 128 --out build/cpu256
python -m parity.public_desi_benchmark --whole-node --backend a100 --workers-per-gpu 1 --repeats 128 --out build/gpu4
```

The CPU commands each use one CPU node with 128 physical cores and 256 hardware
threads. Repeat both CPU runs with `--backend torch-cpu` and fresh output
directories to compare the backends at the same worker counts.
The GPU command uses one node with four A100s. A local run reports
spectra per host-hour. Each rate describes this frozen workload mix.
[Perlmutter architecture](https://docs.nersc.gov/systems/perlmutter/architecture/)

The M5 study includes individual DR1 spectrum decisions, complete function profiles
and matched 1-, 2-, 4- and 8-worker measurements. [CPU validation report](reports/dr1_cpu/README.md)

### Perlmutter A100 acceptance and projection

From this checkout on Perlmutter, activate a Python environment with the project
test and DESI dependencies, CUDA-enabled Torch, and `nsys` and `nvidia-smi` on
`PATH`. Submit from the repository root with your GPU project account. The script
requests one exclusive four-A100 node and uses the activated interpreter for all
steps. It writes results under `$SCRATCH/gp-dla-a100/$SLURM_JOB_ID`.

```sh
sbatch -A "$GPU_ACCOUNT" parity/perlmutter_a100.sbatch
```

The default experiment has the following stages.

1. Score the 240 frozen QMC tuples against the old GP and scalar implementation
   on CUDA FP64. For each trial batch size, replay all 11 frozen DR1 spectra with
   `FILTER=1, maxDLAs=4`. Check both fixed-work and end-to-end parity with the
   existing tolerances and record the first resampling divergence.
2. Run 1, 2, and 4 persistent spectrum workers per A100 at QMC batches of 64,
   128, and 256. Each layout processes the same eight blind targets 32 times
   (256 complete inferences per trial, 16 per worker on average at the largest
   layout). Adjust `--repeats` to test sensitivity to startup and tail costs.
   The second sweep reverses execution order. Count a result only after the
   spectrum completes and its discrete decisions, ordered grid tuple and FITS
   readback match gold. Per-GPU samples track utilization and memory during the
   timing interval. Retain both trial rates and the pooled rate.
3. Repeat the fastest observed layout independently. Use its confirmation rate for
   a projection. In separate diagnostic replays of the baseline and selected
   layouts, retain worker CPU and Voigt times, peak memory, and CUDA copy and
   synchronization events. Host API durations may include waits and overlap device
   copy times. Compare worker counts at fixed QMC batch size and batch sizes at
   fixed worker count. A change smaller than the observed run-to-run spread needs
   a longer replay. A low GPU duty cycle together with high Voigt CPU time supports
   trying more persistent workers if CPU and memory headroom remain. Many small
   transfers or waits with unused device capacity motivate a separate batching
   experiment after worker scaling has been measured.

`grid.json` indexes each result. `samples.xml` retains the raw paired scores.
`parity-b*/report.json` records spectrum parity. The per-trial benchmark JSON
and GPU CSV files hold validated throughput and telemetry. The profile directories
and Nsight traces hold timing evidence. Save the corresponding allocation-level
`sacct -X -j JOBID --format=JobIDRaw,State,AllocNodes,ElapsedRaw,AllocTRES` record
after completion to account for all qualification work, failed attempts and idle
tails.

For an LOA-sized planning scenario, apply the measured confirmation invocation
rate (including startup and golden validation) to an explicit input count.
The historical calibration counted 942,946 QSOs and the delivered run took about
34 CPU-node-hours. If those scopes match, the break-even is **27,734 validated
spectra per GPU-node-hour**. The estimate scales the frozen workload mix. A survey
forecast needs a HEALPix pilot with production I/O, representative refinement
frequency, scheduling tails and delivery overhead. Mocks need their own pilot and
eligible count. The upstream record gives about 36 CPU-node-hours each for London-0
and 2LPT-1. [Historical run](https://github.com/jibanCat/desi_gpy_dla_detection/blob/a4d6374c5ce0d976e83f506d9a15226f78f6c9f9/slurm/nersc/production/README.md#L81-L135)

```sh
python -m parity.a100_projection "$SCRATCH/gp-dla-a100/$JOBID" --spectra 942946 --cpu-node-hours 34
```

The Apple M5 CPU runs this likelihood in FP64. PyTorch on its Metal GPU supports
FP32 and rejects FP64 tensors. A Perlmutter result requires the four-A100 Slurm
run above. [PyTorch MPS precision support](https://docs.pytorch.org/docs/main/notes/mps.html)
· [Future launch-kit design](reports/nersc_launch_kit_plan.md)
