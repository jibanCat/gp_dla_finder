# Mock qualification plan for the GPU Finder (proposed, 2026-12-15)

Status: **proposal for PI review**. Nothing in stages M1 to M4 is authorized yet.
Fourth PI ruling: mocks are the first production target; reuse the existing mock
pipeline's structure, I/O conventions and truth catalogues; report CPU/GPU parity
plus completeness, purity, multiplicity, NHI and redshift recovery against truth.

## 1. What the existing mock pipeline is (read-only audit)

| Item | Existing pipeline (science commit `891db99`, kit `finder/2lpt-v1-kit.2`) |
|---|---|
| Mocks run | LyaCoLoRe 2LPT `qq_desi_y5` v3.0.6, variant `matterhorn-124`, mocks 0 to 4. Mocks 5 to 99 exist as inputs and were not run. |
| Size | about 1.22 million selected quasars and about 1,263 populated nside-16 files per mock |
| Inputs | `spectra-16/<hp//100>/<hp>/{spectra,truth,zbest}-16-<hp>.fits`, separate B/R/Z cameras; `zcat.fits` column `Z` (includes RSD, no redshift error) |
| Selection | `2.0 < Z < 4.25` and TARGETID in the file's fibermap. No SNR, ZWARN or BAL cut at inference. |
| Reader | Same per-spectrum code as real data; different file layout, catalogue and target association. On v3.0.6 `coadd_cameras` succeeds (1,263 of 1,263 files in the mock-0 production logs). On the older v2.8.5 mocks it raises and the code falls back to `fast_resample_spectra` with the truth file's resolution and no coadd afterwards. |
| Model, grid, knobs | Byte-identical to the Nevis production: same trained model (sha256 `5e7a2691...`), same 50,000-sample grid (`4e09f5a9...`), `MAX_DLAS=4`, FILTER on, tau-EB on. The frozen A100 benchmark already ran this science configuration. |
| Outputs | per-window `dlacat-<release>-mockcat-<a>-<b>.fits` (17-column `DLACAT`), per-file `processed-spectra-16-<hp>.h5`, then `combine_dlacat.py`, `add_dla_flags.py`, packaged 23-column catalogue |
| Truth | `hcd_truth_cat.fits` (`NHI`, `Z` with RSD, `TARGETID`, `DLAID`, `SNR`); 966,038 rows in mock 0, 133,450 with log NHI >= 20.3 |
| Scorer | `examples/molly_faithful_pc_plots.py`: same TARGETID, `|dz|/(1+z_truth) < 0.01`, greedy one-to-one in descending predicted NHI; selection `SNR_REDSIDE > 2`, `P_DLA > 0.99`, `DLAFLAG == 0`, Lyman-beta veto, all `bal_cat` targets dropped |
| CPU result | purity 0.849 to 0.853, completeness 0.844 to 0.847 at log NHI >= 20.3 (Lya+Lyb window), stable across the five mocks |
| CPU cost | 41 to 50 CPU node-hours per mock |
| Not measured today | absorber multiplicity, NHI recovery and redshift recovery have no delivered product |

Consequences for the new kit:

1. The Finder's bundled model and the kit's losslessly converted grid apply to the
   mocks unchanged. No new asset conversion is needed.
2. The kit reader gained a **mock layout** (catalogue, positional file list,
   fibermap association, and the legacy fallback route for v2.8.5). Verified
   2026-12-15 against the legacy I/O code and the stored CPU production values,
   20 of 20 checks bitwise, on two v3.0.6 mock-0 files (479 spectra, `coadd_cameras`
   route) and two v2.8.5 mock-1 files (199 spectra, fallback route).
3. The Finder already writes the legacy 17-column catalogue
   (`write_legacy_catalogue`, parity-tested). The runner writes the legacy slice
   file names, so `combine_dlacat.py`, `add_dla_flags.py` and the scorer run
   unchanged from the frozen mirror.
4. The legacy pipeline does not seed its resampler: four CPU runs of the same
   slice agree bitwise on deterministic fields and differ on the M2 to M4 MAP
   fields. Parity against the legacy catalogue is therefore defined per field
   class (section 3), and the legacy file's stored `base_sample_inds` are replayed
   for an exact M2 to M4 comparison.

## 2. Stages

Each stage ends with a sanitized PR comment and a stop for the PI.

| Stage | Input | Purpose | Gate |
|---|---|---|---|
| **M0** reader (no allocation) | 2 files of v2.8.5 mock 1 (the legacy Gate-A slice, 199 spectra) and 2 files of v3.0.6 mock 0 (479 spectra) | mock reader equals the legacy arrays | wavelength, flux, ivar, mask, z and target order bitwise equal to the legacy path under the pinned DESI stack. **Passed 2026-12-15 on all four files (678 spectra), 20 of 20 checks each.** |
| **M1** controlled parity | the same 678 spectra | numerical parity, three comparisons kept separate | see section 3 |
| **M2** truth-scored subset | 32 files of mock 0, every 40th position, about 31,000 spectra and about 1,250 truth absorbers at log NHI >= 20.3 | first completeness, purity, multiplicity, NHI and z recovery; paired against the CPU catalogue on the same sightlines | see section 4 |
| **M3** pilot | 64 contiguous positions of mock 0, about 62,000 spectra, production job shape | runner at scale: resume, receipts, merge, downstream gates, throughput on the production mix | every position accounted for; scorer and flags run unchanged; throughput projection with range |
| **M4** production | mock 0 complete, then the mocks the PI names | catalogue delivery | full-catalogue comparison with the CPU mock-0 result; separate authorization per mock set |

## 3. Numerical parity (M1): three comparisons, never mixed

1. **GPU against CPU, same code, same seed.** Finder scalar on CPU against Finder
   CUDA (and against CUDA with the torch Voigt backend). Frozen tolerances:
   per-sample log likelihood 1e-8 on identical profiles, log evidence 1e-6,
   posteriors 1e-10 absolute and 1e-6 relative, discrete decisions exact, first
   resampling divergence reported. This is the CPU/GPU parity statement.
2. **Finder against the legacy production files, deterministic fields.** Null and
   one-absorber evidences, the 50,000 one-absorber sample log likelihoods, search
   window, SNR, P(null). Expected agreement near 1e-9 (libcerf against SciPy).
3. **Finder against the legacy production files, stochastic fields.** M2 to M4
   evidences and MAP values compared two ways: exactly, by replaying the legacy
   file's recorded partner indices through the Finder; and statistically, against
   the scatter of the four existing legacy runs of the Gate-A slice.

A change of numerical approximation (the torch Voigt kernel) is reported as its
own delta against comparison 1, never folded into a speed number.

## 4. Scoring against truth (M2 onward)

Reused unchanged: the legacy scorer, its matcher, its cuts and its four cells
(log NHI >= 20.0 and 20.3, Lya-only and Lya+Lyb windows), run on the GPU catalogue
and on the CPU catalogue restricted to the same sightlines.

Added (one small script on the same matcher, no new matching rule):

| Quantity | Definition | Reported as |
|---|---|---|
| Completeness, purity | legacy definitions | value, whole-healpix jackknife error, GPU minus CPU paired difference |
| Multiplicity | truth absorbers above threshold inside the valid window per sightline (0, 1, 2, 3+) against selected absorbers | confusion matrix; rates of over- and under-counting; split by pair separation below 3,000, 3,000 to 10,000 and above 10,000 km/s |
| NHI recovery | matched true positives: predicted minus true log NHI | median bias, 16th to 84th percentile width, outlier fraction beyond 0.5 dex, in true-NHI and SNR bins |
| Redshift recovery | matched true positives: velocity offset | median, width, fraction beyond 1,000 km/s |
| Detection probability | per sightline `P_DLA`, GPU against CPU | maximum and distribution of differences; count of threshold crossings at 0.5, 0.9, 0.99 |

Proposed acceptance for M2 (for the PI to set): GPU minus CPU completeness and
purity within the paired jackknife error and below 0.5 percentage points; no
catalogue row gained or lost on a sightline whose CPU and GPU deterministic fields
agree; multiplicity, NHI and z recovery reported for both codes. The multiplicity
table is the first measurement for the open estimator-validity gate
(`docs/GATE_MULTI_ABSORBER.md`): equal numbers on CPU and GPU do not make the
M2 to M4 estimator valid.

## 5. Proposed GPU budget (separate from the 2.5 node-hours already authorized)

| Line | GPU node-hours | Basis |
|---|---:|---|
| Voigt: A100 unit tests and frozen parity suite with the torch backend | 0.5 | one debug job |
| Voigt: benchmark grid with Nsight profiles | 1.5 | workers per GPU 2 to 16, batch 256 to 4096, two trials; includes the NumPy-backend profile at 12 workers per GPU that job 63318016 did not obtain |
| Voigt: one tuning iteration and rerun | 1.0 | |
| Voigt: contingency | 1.0 | |
| **Voigt kernel subtotal** | **4.0** | |
| M1 controlled parity, both Voigt backends | 0.5 | 678 spectra, three runs |
| M2 truth-scored subset | 4.0 | 31,000 spectra at the measured 8,900 per node-hour (12 workers per GPU, job 63318016, including start-up); about 1.5 if the torch Voigt qualifies first |
| M3 pilot | 8.0 | 62,000 spectra at the same rate; about 3 with the torch Voigt |
| Mock: reruns and contingency | 2.5 | |
| **Mock qualification subtotal** | **15.0** | |
| **Total requested** | **19.0** | about 2% of the remaining GPU allocation |

CPU: about 0.5 node-hours for the scalar references of M1 and the downstream
merge and scoring jobs of M2 and M3 (shared QOS). 0.50 of the existing 1.0 CPU
authorization is unspent; an extra 0.5 is requested as margin.

Full mock production is not in this budget. At the measured rate of the existing
backend with 12 workers per GPU it is about 138 GPU node-hours per mock (1.22 million
spectra at 8,873 per node-hour, a projection from DR1 spectra); the torch
Voigt backend is expected to lower that several-fold, to be measured.

## 6. Implementation status (2026-12-16)

| Piece | State |
|---|---|
| Mock reader, oracle, verifier (`kit/desi_reader*.py`, `kit/verify_reader.py --mock`) | done; stage M0 passed |
| Node runner (`kit/run_mock.py`) | first version; checked on a login node with the CPU torch backend on 4 spectra of one mock-0 file: reader subprocess, worker pool, legacy slice file, Finder catalogue, processed file, receipt, resume. Not yet run on a GPU node or on a whole file. |
| Planner for the mock layout, sbatch templates, ledger kinds for M1 to M3 | to do |
| Merge and downstream job (legacy `combine_dlacat.py`, `add_dla_flags.py`, scorer, unchanged) | to do |
| Truth diagnostics script (multiplicity, NHI, z) | to do |
| Replay of the legacy `base_sample_inds` for exact M2 to M4 comparison | to do |

First look, 4 sightlines of mock 0 (not a gate; CPU torch backend against the stored
CPU production values): null evidences bitwise equal; one-absorber evidences within
2.3e-13; posteriors of the three sightlines that stop at one absorber within 1.9e-13;
SNR, z and sky position equal. On the one sightline that climbs to four absorbers the
M2, M3 and M4 evidences differ by -0.04, +1.6 and +3.7 and one of the four MAP
absorbers differs. That is the size the unseeded legacy resampler makes expected, and
it is what comparison 3 of section 3 is for. Two representation differences to carry
into M1: the Finder writes posterior 0 for rungs it did not evaluate where the legacy
file has NaN, and the absorber rows of a sightline come in a different order.
