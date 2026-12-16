# Stage 1 inconclusive | No independent reference for M2-0001-S20

**Stopped at Gate R.** Both pilot-free integrations completed. Neither qualifies as a reference under the [pre-registered criteria](https://github.com/jibanCat/gp_dla_finder/commit/09369ee3444df063ead36485fe856ce04b08c915). Stage 2 did not run. There are no sampler rankings or new calibration results.

The final estimates of mass at or below redshift 3.25 differ by **1.350 percentage points**. The allowed range over *all* checkpoints was **0.200 points**. Even discarding the early snapshots would leave substantial disagreement. The values below are numerical diagnostics, not credible bounds on the probability.

| Layout | Budget | Lower mass | Upper mass | Redshift Q16, nodes | Q16, volume interpolation |
|---|---:|---:|---:|---:|---:|
| 1 | 25% | 16.873% | 83.127% | 3.23761344 | 3.23761668 |
| 1 | 50% | 26.998% | 73.002% | 3.23741781 | 3.23740997 |
| 1 | 100% | 15.229% | 84.771% | 3.25893001 | 3.25892658 |
| 2 | 25% | 14.045% | 85.955% | 3.25913540 | 3.25913542 |
| 2 | 50% | 13.936% | 86.064% | 3.25913509 | 3.25913509 |
| 2 | 100% | 13.878% | 86.122% | 3.25914169 | 3.25914169 |

![Lower-side mass and red absorber redshift Q16 across six integration checkpoints](reference-history.png)

## Why the uncertainty interval moved

The red absorber’s Q16 is the lower endpoint of its central 68% interval. When the lower region carries more than 16% of the mass, that endpoint lies there. When it carries less, the endpoint must lie above the split. Layout 1 crossed that threshold. Its Q16 jumped from about 3.2374 to 3.2589.

The two ways of reading Q16 from a given partition differ by at most 0.00000784. The two final meshes differ by 0.000212 using the primary readout, **46.3% of the narrowest registered central width**. For scale, the allowed range was 2.5%. The final lower-region log masses differ by 0.0080, while the upper-region log masses differ by 0.1167. The main remaining discrepancy is in the mass assigned above the split. Interpolation alone cannot explain it. Layout 2 looks steadier, but the experiment supplies no basis for selecting it as accurate.

## Registered decision

* Across six snapshots the lower probability spanned **13.119 percentage points**. Natural log total, lower and upper masses spanned **1.062, 0.866 and 1.097** respectively, each against 0.01.
* **All 12 marginal quantile checks failed** across both layouts, all checkpoints and both readouts. The narrow-width normalization makes the red Q16 jump particularly large. The absolute values above show its scale.
* **Integrity checks passed.** The same 1,370-pixel S/N 20 input, assigned windows, GP, transmission and continuous PW14 prior were used throughout. Maximum relative geometry error was 4.44e-15. Maximum absolute log-score discrepancy across 128 package checks was 9.55e-12. An independent reconstruction from saved arrays reproduced the six partitions’ masses, quantiles and gate decisions without extra GP calls.
* **Cost** was 4,799,967 integration calls plus 128 separate score checks in 390 seconds on one worker and one numerical thread. The remaining 33 integration calls could not fund the next complete subdivisions within the four regional quotas. No budgets were extended.

![Observed ranges relative to the 16 frozen mass and quantile limits](reference-screen.png)

## PI recommendation

Leave the estimator unchanged. **No sampler has been shown reliable on this case.** This run establishes inadequate numerical convergence of the reference at the approved budget. The two regions cannot yet be interpreted as confirmed physical solutions. The result says nothing about whether one-absorber updates impede exploration.

Method B remains the baseline only. No B, J0, J or H chains were run, so there is no new evidence about mixing within a region or movement between regions. Keep the eight other views and broader validation on hold. If the PI reopens the question, I would first investigate why the two meshes disagree on the upper region using the saved subdivision histories. No extra scoring or retuning has been launched.

[All checkpoints and quantiles](reference-checkpoints.csv) · [Raw summary](reference-results.json) · [Protocol](Reference-protocol.md)

## Reproducibility

The [registration](https://github.com/jibanCat/gp_dla_finder/commit/09369ee3444df063ead36485fe856ce04b08c915)
predates the [recorded integration](https://github.com/jibanCat/gp_dla_finder/commit/3fa23810810929f915d59b05c04ab83bc05c585a).
The [manifest](ref_inputs.json) lists the entire conditional panel. Only
index 0 was evaluated. Both layouts rebuilt the same 1,370 normalized
pixels from the original simulation, with line absorption and S/N 20.
The constructor enforces little-endian array identity. A platform or
backend mismatch stops the run. Neither fitted peaks nor D3 pilot files
are used.

Use the PR checkout with Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1,
Matplotlib 3.11.2 and pytest. The recorded single-threaded run used an
Apple M5. From the repository root, the exported JSON alone suffices
to recreate the CSV and plots, without generating or scoring a spectrum.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=src:.:tools/explorations
e=tools/explorations
python -m pytest -q "$e"/test_ref_*.py
python "$e/ref_report.py" "$e/reference-results.json" build/reference-report
```

The recorded invocation was `python tools/explorations/ref_run.py NEW_DIRECTORY`.
It creates a new output directory and exits with status 2 on an
inconclusive result. A repeat would be a separate experiment. The public
[summary](reference-results.json) contains all interval endpoints, mass
estimates, control scores, ledger and gate reasons. Histogram entries
remain raw diagnostics. Peak identification is conditional on a passing
reference.

The local raw archive includes four NPZ files. Each stores the cell corners,
parent indices, active flags, slab owners, physical coordinates, accelerated
log posterior scores and log contributions including volume. Each slab's
last entry is a midpoint comparator. Exclude it from posterior sums. Earlier
partitions can be reconstructed by truncating at the saved cell counts
and marking parents with children in that prefix as inactive.

From the extracted archive, run
`python tools/explorations/audit_reference.py focal` for the independent
audit. It replays the saved partition and score records without loading
the fitter or re-evaluating the likelihood. The source hashes identify the
original run. A successful replay establishes that the tables follow from
the recorded nodes. It cannot detect posterior mass missed by both meshes.
