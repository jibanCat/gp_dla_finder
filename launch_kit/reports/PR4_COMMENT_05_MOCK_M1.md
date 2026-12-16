## Mock qualification, stage M1: numerical parity passes, the CPU-production difference is the random draw, and a first measure of that draw's effect

**Result in one line** On 678 mock sightlines the A100 backend equals the scalar reference on every rung to 8e-12, the unchanged Finder reproduces the CPU mock production exactly when it is given that production's own stored draws, and the M2 to M4 difference reported earlier (up to 3.7 nats on one sightline) is therefore the resampling stream and nothing else. The three questions are kept separate below.

**Setup** Frozen Finder `963b4fd`, NumPy Voigt, the frozen science configuration on the deployed sampling grid. Four mock files that the CPU pipeline already processed: two of LyaCoLoRe 2LPT v3.0.6 mock 0 (479 sightlines; `coadd_cameras` route) and two of v2.8.5 mock 1 (199 sightlines; fast-resample route). Inputs come from the reader that stage M0 verified bitwise against the legacy pipeline. Jobs: 63323162 (one A100 node, 12 workers per GPU, batch 256, seeds 0, 1, 2; 0.2881 GPU node-hours of the 15.0 approved) and 63323180 (one CPU node, scalar backend, 128 workers; 0.3378 CPU node-hours). Both completed with every step exiting 0.

### 1. Controlled numerical parity: same code, same stream, different backend

A100 (batch 256) against scalar CPU, both at seed 0. Every rung is deterministic given the seed, so everything is gated at the Finder's frozen tolerances (log evidence 1e-6, posterior 1e-10 absolute + 1e-6 relative, catalogue 1e-10).

| Mock | Sightlines | Max abs Δ log evidence (null, M1, M2, M3, M4) | Max abs Δ posterior | Rungs evaluated differ | Selected model differs | Catalogue rows differ (max abs Δ) | Verdict |
|---|---:|---|---:|---:|---:|---:|---|
| v3.0.6 mock 0 | 479 | 0, 8.3e-12, 6.0e-12, 3.2e-12, 2.2e-12 | 1.7e-13 | 0 | 0 | 0 (5.8e-14) | PASS |
| v2.8.5 mock 1 | 199 | 0, 1.7e-12, 1.1e-12, 1.7e-12, 1.1e-12 | 1.5e-13 | 0 | 0 | 0 (7.9e-14) | PASS |

### 2. Finder against the CPU mock production

**2a. Rungs that do not use the random stream (gated).** Null and one-absorber evidence on all 678 sightlines; and, on the 518 sightlines where both runs stop at one absorber, posteriors, selected model and catalogue rows.

| Mock | Max abs Δ log evidence (null, M1) | Sightlines judged in full | Max abs Δ posterior | Selected model differs | Catalogue rows differ (max abs Δ) | Verdict |
|---|---|---:|---:|---:|---:|---|
| v3.0.6 mock 0 | 0, 3.1e-12 | 363 of 479 | 4.2e-13 | 0 | 0 (1.5e-13) | PASS |
| v2.8.5 mock 1 | 0, 2.0e-12 | 155 of 199 | 3.0e-13 | 0 | 0 (2.1e-13) | PASS |

**2b. Controlled replay of the stored draws (the 3.7-nat question).** The legacy pipeline draws the partners of absorbers 2 to 4 from an unseeded global stream, but its output files keep what was drawn (`base_sample_inds`) and every per-sample score. `kit/replay_mock.py` hands those stored indices to the Finder in place of its seeded stream; the estimator code is untouched (the resampler is already a callable). All 160 sightlines whose CPU-production run went past one absorber:

| Quantity, Finder on the production's draws vs the production | v3.0.6 mock 0 (116) | v2.8.5 mock 1 (44) |
|---|---:|---:|
| Max abs Δ log evidence, any rung M1 to M4 | 1.7e-11 | 3.2e-12 |
| Max abs Δ per-sample log likelihood, any rung (50,000 samples each) | 2.0e-10 | 8.0e-11 |
| Samples evaluated by one side only | 0 | 0 |
| Same rungs evaluated | 116 of 116 | 44 of 44 |
| Same selected model | 116 of 116 | 44 of 44 |
| Same reported absorbers (z and log N_HI to 1e-10) | 116 of 116 | 44 of 44 |

The same 160 sightlines with the Finder's own stream (seed 0) differ from the production by up to 5.7 (M2), 2.4 (M3) and 3.7 (M4) nats, select a different model in 7 cases and report at least one different absorber in 92. On TARGETID 150027998, the sightline of the earlier first look, the replay gives Δ log evidence (0, 2.3e-13, 0, 2.3e-13, 0) and the same four absorbers; seed 0 gives (0, 2.3e-13, −0.04, +1.58, +3.66).

**Conclusion for 2:** the port is numerically faithful on mock data for every rung. A Finder run and the CPU production are two realizations of the same stochastic estimator.

### 3. Stochastic stability of the estimator (not a gate)

Four realizations per sightline: Finder seeds 0, 1, 2 and the production's unseeded draw. Only sightlines that go past one absorber are affected (160 of 678, 24%).

| Spread between the four realizations | v3.0.6 mock 0 | v2.8.5 mock 1 |
|---|---:|---:|
| Sightlines past one absorber | 116 of 479 | 44 of 199 |
| log evidence M2: median standard deviation; largest range | 0.14; 6.7 | 0.14; 1.8 |
| log evidence M3: same | 0.31; 4.1 | 0.35; 2.6 |
| log evidence M4: same | 0.57; 5.6 | 0.64; 3.5 |
| Absorber probability 1 − P(null): largest range | 0.0026 | 0.0020 |
| Decisions changed at P > 0.5, 0.9, 0.98 | 0, 0, 0 | 0, 0, 0 |
| Selected model differs | 6 sightlines | 2 sightlines |
| Catalogue rows per realization | 279, 279, 280, 282 | 123, 123, 124, 123 |
| Rows with log N_HI ≥ 20.3 per realization | 41, 40, 40, 42 | 10, 10, 10, 10 |
| Reported z of an absorber: median range; 90th percentile | 1.9e-4; 9.5e-4 | 3.5e-4; 7.8e-3 |
| Reported log N_HI of an absorber: median range; 90th percentile; largest | 0.10; 0.32; 1.52 dex | 0.14; 0.38; 1.26 dex |

(Absorber rows are matched in redshift order on the sightlines past one absorber where all four realizations report the same, non-zero number of rows: 235 and 109 absorbers.)

What this says: whether a sightline has an absorber is stable to 0.3% in probability and never changed a decision here. How many absorbers (1 in 20 of the multi-absorber sightlines) and, more visibly, the reported column density of absorbers in multi-absorber sightlines (median 0.1 dex, a tenth of them above 0.3 dex) depend on the draw. This is a property of the inherited estimator, present in the CPU production equally; nothing in this PR changes it.

### Throughput on mock files (first look, not a benchmark)

A100 node, NumPy Voigt, 12 workers per GPU: the second file of each mock, after worker start-up, ran at 244 spectra in 32.3 s and 85 in 24.9 s; the scalar CPU node (128 workers) took 67.7 s and 59.5 s for the same files. Mean GPU utilisation 1.7%, 6.9 GiB peak per GPU. Three in four mock sightlines stop at one absorber, so mock files are cheaper per spectrum than the eight representative DR1 targets of the benchmarks above. Stage M2 (32 files) will give a real rate.

### Open scientific questions for the PI

1. **Is the draw-to-draw scatter of N_HI in multi-absorber sightlines acceptable?** M2 will put it next to the error against truth, which is the relevant scale. If it is not small against that error, the options (more resampled samples, a fixed seed as the production convention, averaging realizations) are estimator or protocol decisions for a separate change.
2. **Seed convention for production.** Seed 0 per spectrum makes a rerun reproducible, which the CPU production was not. I will keep seed 0 unless told otherwise.
3. **Representation differences against the legacy files**, all benign and listed for the record: rungs not evaluated carry posterior 0 in the Finder and NaN in the legacy file; absorber rows are ordered differently; legacy P_DLA can exceed 1 by 1e-13.

### Commands (launch kit, local repository, commit to follow in the kit PR; the Finder checkout is `963b4fd`)

```bash
# A100 node, per mock and seed (one srun step each)
python kit/run_mock.py --mock KEY --positions A:B --out OUT/KEY/seed-S --backend a100 --workers-per-gpu 12 --seed S
# CPU node
python kit/run_mock.py --mock KEY --positions A:B --out OUT/KEY/scalar --backend scalar --workers 128 --seed 0
python kit/replay_mock.py --mock KEY --position P --out OUT/KEY/replay-P --backend scalar --workers 128
# comparisons
python kit/compare_mock_runs.py --a GPU/KEY/seed-0 --b CPU/KEY/scalar --out parity-KEY.json
python kit/compare_mock_runs.py --a GPU/KEY/seed-0 --b CPU_PRODUCTION --b-legacy --out legacy-KEY.json
python kit/mock_seed_stability.py --runs GPU/KEY/seed-0 GPU/KEY/seed-1 GPU/KEY/seed-2 CPU_PRODUCTION --out stability-KEY.json
```

### Limitations

- Four files, 678 sightlines, two mocks. No truth comparison yet: completeness, purity, multiplicity, N_HI and redshift recovery are stage M2.
- The stability table has four realizations per sightline, one of them from different code (shown in 2b to be the same calculation).
- The kit that produced this is not on GitHub yet; I will push it as the separate draft PR you approved so these commands can be checked.

**Next** Stage M2: 32 files of v3.0.6 mock 0 (about 31,000 sightlines) on the A100 with truth scoring, paired with the CPU catalogue. I will report M2 and stop for your review before M3.
