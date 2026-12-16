## Mock stage M2, seed check: the purity difference is the size of the difference between two Finder seeds. The CPU catalogue is the best of four random streams in every cell, which four exchangeable streams do one time in four. A systematic offset below about half a point is not excluded.

Follow-up to the M2 report above. Seeds 1 and 2 on the same 32 files (jobs 63332239 and 63332248, 0.831 and 0.832 GPU node-hours, 32 of 32 files each, archived and verified), scored by the same job (63334674, 63334682). Nothing else changed: frozen `963b4fd`, NumPy Voigt, same layout.

![M2 scores, three seeds](https://raw.githubusercontent.com/jibanCat/gp_dla_finder/FIGURE_SHA/launch_kit/reports/figures/m2_score_seeds.png)

### Purity and completeness, four random streams on identical sightlines and truth

| Cell | | Seed 0 | Seed 1 | Seed 2 | CPU production | Largest seed-to-seed difference | Seed mean minus CPU |
|---|---|---:|---:|---:|---:|---:|---:|
| ≥ 20.0, Lyα | Purity | 0.8572 | 0.8669 | 0.8634 | 0.8677 | 0.0097 | −0.0052 |
| | Completeness | 0.8562 | 0.8556 | 0.8598 | 0.8610 | 0.0042 | −0.0038 |
| ≥ 20.0, Lyα + Lyβ | Purity | 0.8471 | 0.8541 | 0.8493 | 0.8545 | 0.0070 | −0.0043 |
| | Completeness | 0.8216 | 0.8231 | 0.8250 | 0.8254 | 0.0034 | −0.0022 |
| ≥ 20.3, Lyα | Purity | 0.8646 | 0.8664 | 0.8669 | 0.8727 | 0.0023 | −0.0068 |
| | Completeness | 0.8662 | 0.8616 | 0.8653 | 0.8671 | 0.0046 | −0.0027 |
| ≥ 20.3, Lyα + Lyβ | Purity | 0.8539 | 0.8543 | 0.8525 | 0.8618 | 0.0018 | −0.0082 |
| | Completeness | 0.8419 | 0.8359 | 0.8411 | 0.8426 | 0.0060 | −0.0030 |

In counts these are a handful of rows. False positives (CPU; seeds 0, 1, 2): 221; 240, 221, 229 at ≥ 20.0 Lyα and 138; 148, 145, 145 at ≥ 20.3 Lyα. True positives: 1,449; 1,441, 1,440, 1,447 and 946; 945, 940, 944.

### Reading

1. **Seed 0 against seed 1 differs by as much as seed 0 against the CPU catalogue** (0.97 against 1.04 points of purity at ≥ 20.0, Lyα). The paired jackknife error I quoted (about 0.4 points) describes which sightlines were sampled. It does not include the random stream, so the acceptance I proposed (difference within that error and below 0.5 points) could not have been met reliably by two runs of the same code with different seeds. That acceptance was mis-specified, and the error was mine.
2. **The CPU catalogue is the highest of the four in all eight rows.** That is the outcome I said I would stop on, so I am stopping, and this is what the evidence does and does not support:
   - The CPU production's stream and a Finder seed are draws from the same distribution. The legacy `searchsorted_method` and the Finder's resampler are the same algorithm (normalise, cumulative sum, `searchsorted` on `RandomState` uniforms); only the numbers differ. With the production's stored draws the Finder reproduced it to 1.7e-11 (stage M1).
   - Among four exchangeable streams one has to be the best, and it is the CPU one with probability one in four. The eight rows are not eight tests: they share sightlines, and purity and completeness move together.
   - Row counts above the cuts do not single out the CPU stream. For every pair of streams, 120 to 200 sightlines change their number of rows with P_DLA > 0.99 above the floor, with net differences of ±2 to ±23 rows. Net over the square root of the discordant count: seed against seed −1.7 to +1.7; seed against CPU −0.4 to +1.8.
   - Against this, at ≥ 20.3 the three seeds lie close together (0.1 to 0.2 points) and 0.6 to 0.9 below the CPU value. Taking the seed spread at face value that is a 2 to 3 sigma outlier (t test on two degrees of freedom, p of 0.02 to 0.04), but a spread estimated from three points is itself uncertain by a factor of two or more, and the same seeds differ by 0.7 to 1.0 points at ≥ 20.0.
   - **Conclusion:** no evidence of a systematic difference between the Finder and the CPU production, and the mechanism for one is ruled out by the replay. Four streams on 32 files cannot exclude an offset below about half a point. The CPU production has a single realization of its stream, so more Finder seeds cannot sharpen this; only more sightlines can.
3. **Stream noise at this sample size is about 0.2 to 0.5 points of purity and 0.2 to 0.3 of completeness** (standard deviation over the three seeds, by cell). It should fall as the inverse square root of the number of sightlines, to under 0.1 point on a full mock (37 times more sightlines). That is the number to hold a GPU-against-CPU comparison of a full mock to.

### Stability across the four streams (9,638 sightlines past one absorber; nothing gated)

| Quantity | Four streams | Two streams (first report) |
|---|---|---|
| Standard deviation of log evidence, M2 / M3 / M4, median | 0.15 / 0.34 / 0.63 nat | 0.10 / 0.25 / 0.45 |
| Largest range of log evidence, M2 / M3 / M4 | 26 / 27 / 40 nat | 14.7 / 17.2 / 27.7 |
| Selected model not the same in all streams | 404 sightlines (4.2%) | 205 (2.1%) |
| Detection probability, largest range | 0.025; decisions changed at 0.5 / 0.9 / 0.98: 0 / 0 / 8 | 0.0096; 0 / 0 / 2 |
| Catalogue rows (seed 0, 1, 2, CPU) | 26,375 / 26,389 / 26,382 / 26,385 | |
| Rows with log N_HI ≥ 20.3 | 2,752 / 2,737 / 2,747 / 2,731 | |
| Rows that stay within 0.002 in z and 0.1 dex in all streams (22,660 rows on sightlines with equal row counts) | 45% | 67% |
| Rows that stay within 0.01 in z and 0.3 dex in all streams | 80% | 90% |

Detection is stable: no decision changes at 0.5 or 0.9 on any of the 32,888 sightlines. Which multi-absorber model is selected and the reported parameters of its absorbers are not: on sightlines with more than one absorber candidate, one row in five moves by more than 0.01 in redshift or 0.3 dex across four streams. The deterministic parity gate passed identically for seeds 1 and 2 (max 2.5e-10 on 32,888 sightlines).

One count for open item 4 of the first report: 6,978 of the 32,888 sightlines (21%) have z_QSO below 2.1503 and take the prior of a quasar at that floor, as in the legacy code.

### Reproduce

```bash
bin/submit.sh --kind mock --script slurm/mock_a100.sbatch --time 1:05:00 --qos regular --submit -- 1 KEY:0:1264:40
MOCK_STABILITY_RUNS="<seed-0 run> <seed-2 run>" bin/submit.sh --kind mock-cpu --script slurm/mock_score.sbatch \
    --time 0:45:00 --cpus 16 --submit -- KEY <seed-1 run>
python kit/plot_mock_score.py --scores "A100, seed 0=<score.json>" "A100, seed 1=<score.json>" "A100, seed 2=<score.json>" --out m2_score_seeds.png
```

The pairwise row-count comparison was an ad hoc script over the slice catalogues (rows with P_DLA > 0.99 above each floor, per sightline, for each pair of runs); I can add it to the kit if you want it kept.

### For your decision

1. **M2 acceptance.** I suggest replacing the 0.5-point criterion by: deterministic rungs equal (met), and GPU-minus-CPU purity and completeness within the measured seed-to-seed spread at the same sample size (met at ≥ 20.0; at ≥ 20.3 the CPU value is 0.6 to 0.9 points above three seeds that happen to agree to 0.2). Whether that is enough to proceed is yours to say.
2. **If you want the half-point question closed before production**, the efficient test is more sightlines, not more seeds: stage M3 (64 contiguous files, about 0.8 node-hours with the torch Voigt or 1.6 with NumPy) doubles as that test, and a full mock brings stream noise under 0.1 point.
3. **The instability of selected multiplicity and of absorber parameters between streams** (table above) is the larger scientific question, and it applies to the existing CPU catalogues equally.
4. Voigt backend and budget for a full mock, as in the first report.

Ledger: mock pool 2.80 of 15.0 GPU node-hours used (M2 line: 2.51 of the 4.0 planned); CPU pool 0.85 of 1.5.

Stopped before M3. No merge requested.
