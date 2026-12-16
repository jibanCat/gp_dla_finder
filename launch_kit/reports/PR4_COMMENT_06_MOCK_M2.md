## Mock stage M2, first report: parity holds on 32,888 sightlines and recovery against truth is measured; purity is 0.7 to 1.0 points below the CPU catalogue, which is outside the acceptance I proposed. Two more seeds are running to say whether that is random-stream noise. M3 is not started.

**Setup** 32 files of the v3.0.6 2LPT mock 0 (every 40th of the 1,264), 32,888 sightlines, frozen Finder `963b4fd`, science configuration of the CPU production (deployed 50,000-sample grid, FILTER on, up to four absorbers, tau-EB), A100 backend with the NumPy Voigt, 12 workers per GPU, batch 256, seed 0. Job 63325405: 32 of 32 files, every sightline completed, 26,375 absorber rows, 0.848 GPU node-hours, archived and checksum-verified. Scoring job 63331493 (0.010 CPU node-hours). The reference is the CPU production's catalogue and per-sightline evidences for the same sightlines. Kit code: draft PR #10 at `4ae4fe6`.

The three questions are kept apart, as asked.

### 1. Controlled numerical parity

| Comparison | Sightlines | Gate | Result |
|---|---:|---|---|
| A100 Finder against the CPU production, null and one-absorber evidences (no random numbers involved) | 32,888 | abs Δ log evidence ≤ 1e-6 | **PASS**, max 2.5e-10 |
| Same, sightlines where both codes stop at one absorber: posteriors, selected model, catalogue rows | 23,250 | posteriors 1e-10 + 1e-6 relative; rows 1e-10; decisions exact | **PASS**, posteriors 8.0e-13, rows 7.4e-13, no decision differs |
| A100 with the torch Voigt (PR #9 `102e7f0`) against this run, same seed, every rung | 32,888 | all frozen tolerances | **PASS**, max abs Δ log evidence 1.8e-12 (details on PR #9) |

Not repeated at this scale: the scalar-CPU Finder against the A100 with the same seed (passed on 678 sightlines in stage M1), and the replay of the CPU production's stored draws (160 of 160 in M1). Both need CPU node time that the remaining CPU budget does not cover for 32 files.

### 2. Stochastic estimator stability (two random streams: Finder seed 0 and the CPU production's)

On the 9,638 sightlines that go past one absorber the two runs use different random draws for the M2 to M4 rungs. Nothing here is gated.

| Quantity | Value |
|---|---|
| Range of log evidence between the two, M2 / M3 / M4 | median 0.14 / 0.35 / 0.64 nat; 90th percentile 0.67 / 1.23 / 2.05; maximum 14.7 / 17.2 / 27.7 |
| Rungs evaluated differ (the ladder stops at a different rung) | 135 sightlines |
| Selected model differs | 205 sightlines (2.1% of the 9,638; 0.6% of all) |
| Detection probability, largest difference | 0.0096; decisions changed at 0.5 / 0.9 / 0.98 / 0.99: 0 / 0 / 2 / 6 |
| Catalogue rows | 26,375 and 26,385 |
| Rows with log N_HI ≥ 20.3 | 2,752 and 2,731 |
| Reported parameters, 23,231 rows on sightlines with equal row counts | z differs by median 6.6e-5, 90th percentile 9.0e-4, maximum 0.79; log N_HI by median 0.03 dex, 90th percentile 0.25, maximum 3.3 |
| Same rows within 0.002 in z and 0.1 dex / within 0.01 and 0.3 dex | 67% / 90% |

The maxima are larger than in stage M1 (6.7 nat on 160 sightlines) because the sample is 60 times larger. One in ten reported absorbers on multi-absorber sightlines moves by more than 0.01 in redshift or 0.3 dex in column density when only the random stream changes. This is a property of the M2 to M4 estimator, present in the CPU production as much as here, and a fixed seed makes it reproducible, not smaller.

### 3. Recovery against mock truth

Legacy scorer, unchanged (`examples/molly_faithful_pc_plots.py` of the production's science commit): its matcher, cuts and definitions; SNR > 2, P_DLA > 0.99, DLAFLAG = 0, Lyman-beta veto, BAL sightlines excluded, truth restricted to processed sightlines (13,641 after cuts). `kit/score_mock.py` imports that matcher, reproduces the scorer's own headline numbers to 5e-5, and adds delete-one-file jackknife errors and the tables below.

![M2 scores](https://raw.githubusercontent.com/jibanCat/gp_dla_finder/4ae4fe6195552b1b35d84a266a16602435c43559/launch_kit/reports/figures/m2_score_seed0.png)

| log N_HI floor, window | Code | Selected | True positives | Truth | Purity | Completeness |
|---|---|---:|---:|---:|---:|---:|
| ≥ 20.0, Lyα | A100 | 1,681 | 1,441 | 1,683 | 0.857 ± 0.007 | 0.856 ± 0.006 |
| | CPU production | 1,670 | 1,449 | 1,683 | 0.868 ± 0.008 | 0.861 ± 0.006 |
| ≥ 20.0, Lyα + Lyβ | A100 | 2,028 | 1,718 | 2,091 | 0.847 ± 0.007 | 0.822 ± 0.006 |
| | CPU production | 2,020 | 1,726 | 2,091 | 0.855 ± 0.007 | 0.825 ± 0.006 |
| ≥ 20.3, Lyα | A100 | 1,093 | 945 | 1,091 | 0.865 ± 0.011 | 0.866 ± 0.009 |
| | CPU production | 1,084 | 946 | 1,091 | 0.873 ± 0.011 | 0.867 ± 0.010 |
| ≥ 20.3, Lyα + Lyβ | A100 | 1,328 | 1,134 | 1,347 | 0.854 ± 0.010 | 0.842 ± 0.008 |
| | CPU production | 1,317 | 1,135 | 1,347 | 0.862 ± 0.010 | 0.843 ± 0.009 |

**A100 minus CPU production, paired on the same sightlines** (jackknife error of the difference):

| Cell | Purity | Completeness |
|---|---:|---:|
| ≥ 20.0, Lyα | −0.0104 ± 0.0045 | −0.0048 ± 0.0024 |
| ≥ 20.0, Lyα + Lyβ | −0.0073 ± 0.0037 | −0.0038 ± 0.0026 |
| ≥ 20.3, Lyα | −0.0081 ± 0.0047 | −0.0009 ± 0.0045 |
| ≥ 20.3, Lyα + Lyβ | −0.0079 ± 0.0049 | −0.0007 ± 0.0041 |

**This does not meet the acceptance I proposed in the plan** (difference within its paired error and below 0.5 points). Purity is lower in all four cells by 0.7 to 1.0 points, 1.6 to 2.3 times the paired error. The four cells share sightlines, so this is close to one observation, not four. In counts, at ≥ 20.0 in the Lyα window: 11 more selected rows, 8 fewer true positives, so 240 false positives against 221.

What is established about its origin:

- It arises only on sightlines that go past one absorber. On the 23,250 that stop at one, the two catalogues are equal row for row (section 1).
- In stage M1 the Finder reproduced the CPU production on such sightlines to 1.7e-11 when given the production's stored draws. So the two codes compute the same function, and what differs here is the random stream.
- A sign test on sightlines where the two catalogues have different numbers of rows above the cuts does not show a significant direction: 105 with more rows on the A100 against 89 with fewer at ≥ 20.0 (p = 0.28), 78 against 57 at ≥ 20.3 (p = 0.085).

What is not established: whether a difference of this size is ordinary between two random streams. The jackknife error describes sightline sampling; it does not describe the spread between streams. **Two more realizations of the same 32 files (seeds 1 and 2, jobs 63332239 and 63332248, inside the M2 budget line) are running** and will be scored the same way. If the three Finder seeds scatter around the CPU value by this much, the difference is estimator noise and the question becomes whether that noise is acceptable. If all three sit below it, there is a systematic difference between the streams that M1 did not expose, and I will stop there and report.

**Multiplicity** (≥ 20.0, Lyα + Lyβ; rows: truth absorbers on the sightline; columns: selected absorbers 0, 1, 2, 3+):

| Truth | A100: 0 | 1 | 2 | 3+ | CPU: 0 | 1 | 2 | 3+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11,546 | 234 | 3 | 0 | 11,560 | 220 | 3 | 0 |
| 1 | 276 | 1,313 | 54 | 0 | 274 | 1,316 | 53 | 0 |
| 2 | 10 | 56 | 124 | 7 | 9 | 54 | 127 | 7 |
| 3+ | 0 | 3 | 6 | 9 | 0 | 2 | 7 | 9 |

Truth pairs on one sightline with both members recovered, by velocity separation (A100 / CPU / total): below 3,000 km/s 3 / 4 / 19; 3,000 to 10,000 km/s 29 / 30 / 44; above 10,000 km/s 117 / 120 / 170. Pairs closer than 3,000 km/s are almost never recovered as two, as the model's minimum separation implies.

**Column density and redshift of selected true positives** (≥ 20.0, Lyα + Lyβ; median, 16th to 84th percentile):

| Bin | n (A100) | log N_HI − truth, A100 | CPU | Velocity offset, A100 (km/s) |
|---|---:|---|---|---|
| All | 1,718 | +0.007 (−0.096 to +0.136) | +0.009 (−0.097 to +0.138) | +2 (−115 to +103) |
| True log N_HI 20.0 to 20.7 | 1,152 | +0.023 (−0.083 to +0.157) | +0.021 (−0.086 to +0.162) | +1 (−97 to +86) |
| 20.7 to 21.2 | 426 | −0.013 (−0.121 to +0.088) | −0.015 (−0.125 to +0.082) | +2 (−142 to +121) |
| ≥ 21.2 | 140 | −0.035 (−0.117 to +0.053) | −0.031 (−0.133 to +0.063) | +32 (−151 to +260) |
| SNR 2 to 4 | 641 | +0.013 (−0.132 to +0.202) | +0.010 (−0.133 to +0.192) | −4 (−162 to +168) |
| SNR 4 to 8 | 601 | +0.009 (−0.090 to +0.132) | +0.011 (−0.094 to +0.134) | +5 (−104 to +101) |
| SNR ≥ 8 | 476 | +0.002 (−0.071 to +0.085) | +0.004 (−0.072 to +0.086) | +2 (−67 to +62) |

Outliers: 1.2% (A100) and 1.0% (CPU) beyond 0.5 dex; 0.47% and 0.29% beyond 1,000 km/s. Recovery of matched absorbers is the same in the two codes to within these widths.

### 4. Throughput on the mock mix

| | NumPy Voigt (`963b4fd`, this run) | Torch Voigt (PR #9, job 63330684) |
|---|---:|---:|
| Sightlines per charged GPU node-hour | 38,790 | 76,290 |
| Mean GPU utilisation | 8% | 86% |
| Projection for all 1,221,682 sightlines of mock 0 | about 31.5 node-hours | about 16 node-hours |

The mock mix is four times cheaper per sightline than the frozen 8-target benchmark (10,681 per node-hour), because seven in ten mock sightlines stop after one absorber. The projection assumes every 40th file is representative.

### Reproduce

```bash
# run (one A100 node), then score on a CPU node; KEY names the pinned mock
bin/submit.sh --kind mock --script slurm/mock_a100.sbatch --time 1:45:00 --qos regular --submit -- 0 KEY:0:1264:40
bin/submit.sh --kind mock-cpu --script slurm/mock_score.sbatch --time 0:45:00 --cpus 16 --submit -- KEY <archived run>/KEY/seed-0
# the three reports the scoring job writes
python kit/compare_mock_runs.py --a <run> --b <CPU production processed dir> --b-legacy --out compare.json
python kit/mock_seed_stability.py --runs <run> <CPU production processed dir> --catalogues <run> <CPU catalogues> --out stability.json
bin/desi_py.sh kit/score_mock.py --mock KEY --run <run> --reference <CPU production processed dir> --out score/
python kit/plot_mock_score.py --scores "A100, seed 0=score/score.json" --out m2_score_seed0.png
```

### Open, for your review

1. **The purity difference** above. The seed runs will say whether it is stream noise; the acceptance threshold itself is yours to set.
2. **Scatter of reported parameters on multi-absorber sightlines** between random streams (section 2). Is a catalogue in which one in ten such rows moves by more than 0.3 dex or 0.01 in z with the seed acceptable for the intended use, and should the catalogue carry a per-row stability flag? This concerns the estimator, which this PR does not change.
3. **Seed convention.** The Finder seeds every sightline with the same seed; the CPU production carried one unseeded stream across sightlines. Neither is wrong, but the Finder's choice means every sightline sees the same uniform draws.
4. **Prior floor.** Sightlines with z_QSO below 2.1503 take the prior of a quasar at that floor, as in the legacy code (the Finder warns). Not counted here.
5. **Budget for a full mock.** At the measured rates mock 0 needs about 31.5 GPU node-hours with the NumPy Voigt or about 16 with the torch Voigt. The mock pool has 11.7 of 15 node-hours left after the two seed runs are reserved. A full mock therefore needs both your choice of Voigt backend and a budget decision.

Ledger: mock pool 1.14 of 15.0 GPU node-hours used and 2.17 reserved; CPU pool 0.84 of 1.5 used.

I am stopping before M3 as instructed, and will add the seed results here when the two runs are scored. No merge requested.
