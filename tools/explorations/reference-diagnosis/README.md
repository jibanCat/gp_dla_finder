# Why Stage 1 stopped

**The strongest explanation is delayed or absent refinement of cells touching a narrow posterior peak.** Layout 1 left two initial cells untouched. Their physical extent accounts for 84% of the final difference in upper-region mass between the layouts. This identifies where the estimates disagree. It does not tell us which estimate is correct.

This retrospective analysis uses the [sealed M2-0001-S20 run](https://github.com/jibanCat/gp_dla_finder/pull/5#issuecomment-7770224948) at [3fa2381](https://github.com/jibanCat/gp_dla_finder/commit/3fa23810810929f915d59b05c04ab83bc05c585a). This analysis added no likelihood calls, quadrature nodes, pilot fits or sampler runs. [Gate R](../Reference-protocol.md) remains failed. All post-hoc bins below are diagnostic. We retain the supplied count and ordered assignment, both free pairs, the gap, the GP likelihood and the continuous PW14 prior.

## 1. Locate the disagreement before interpreting it

A and B divide the **red** absorber at redshift 3.25, with equality in A. The words blue and red name the two absorbers in increasing redshift order. The boxes in B constrain **both** absorbers. Root IDs count from zero within the initial mesh of layout 1, region B.

We replayed the registered regional sums over current leaves. Parents and midpoint comparators never enter those sums. To keep numbers readable, we added 471 to every stored log weight before exponentiation, including A. This single common scale preserves relative masses. None of the regional entries below is a probability.

| Layout | Budget | A | B | B in untouched pair | B in late pair | B in red tail | Remaining B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25% | 0.06070 | 0.29906 | 6.66e-7 | 8.53e-7 | 4.71e-11 | 0.29906 |
| 1 | 50% | 0.12922 | 0.34942 | 6.66e-7 | 8.53e-7 | 5.15e-11 | 0.34942 |
| 1 | 100% | 0.14320 | 0.79716 | 6.66e-7 | 0.44762 | 5.60e-11 | 0.34954 |
| 2 | 25% | 0.14401 | 0.88136 | 0.08353 | 0.43084 | 0.01591 | 0.35107 |
| 2 | 50% | 0.14426 | 0.89087 | 0.08311 | 0.43886 | 0.01680 | 0.35209 |
| 2 | 100% | 0.14436 | 0.89580 | 0.08308 | 0.44232 | 0.01736 | 0.35305 |

![Unnormalized regional mass and signed decomposition](mass.png)

The upper panels trace the recorded partition every 100 completed splits plus the registered snapshots. Intermediate estimates can overshoot as children replace parents. At full budget A differs by only 0.00115 on the plotted scale. B differs by **0.09864**. The following disjoint contributions are layout 2 minus layout 1.

* **Untouched pair, +0.08307.** Layout 1 roots 3445 and 3450 span blue redshift 3.21925–3.22100, blue log N 19.32–20.38, red redshift 3.25775–3.26125 and red log N 17.20–18.26. Only 32 final Gauss nodes lie in those two cells in layout 1, versus 40,774 in layout 2. The best recorded log scores there are −470.52 and −452.27.
* **Late pair, −0.00531.** Roots 3745 and 3750 have the same limits except for blue redshift 3.22100–3.22275. Their combined layout 1 mass rises from less than 0.000001 at half budget to 0.44762 at the end.
* **Red tail, +0.01736.** This is all B with red log N above the 18.26 grid face. Its best sampled log score is −478.74 in layout 1 and −452.98 in layout 2. This second discrepancy matters even if the first two boxes are resolved.
* **Everything else in B, +0.00351.** The contributions are signed. The 84% is a share of the observed net difference, never an estimate of missing posterior probability.

We assign archived Gauss nodes to the same physical boxes in both layouts. The box boundaries are exact mesh faces only in layout 1. Layout 2 cells can straddle them, so these are binned estimates. The raw [mass and score records](geometry.json) retain the full precision.

## 2. Separate the numerical mechanism from the geometry

![Actual leaf rectangles on a common fixed plane](meshes.png)

On this slice the orange patch intersects root 3445. The blue column cut at 19.32 passes very close to the region of high scores. Quadrature at the coarse nodes and the midpoint can miss a corner together, so their **absolute** discrepancy stays small despite a large **relative** disagreement. A narrow peak just beyond the face does not force its neighbour to split.

The [scheduler](../ref_tree.py) gives every tenth split to the largest remaining volume. We reproduced all 3,229 such selections in B of layout 1 from the recorded geometry and parent sequence. Of 6,000 original cells, 2,767 remained whole. The four boxes above have identical nominal side lengths. Their floating-point volumes differ in the last digits. Before removing already split cells, the late pair ranks 1,667 and 1,670 in the volume queue, the untouched pair 4,970 and 4,973. The late pair first splits on **B splits 16,650 and 16,680**, both volume choices. The untouched pair never gets that opportunity. The ranking concerns selection order. We found no corresponding defect in volume weights.

![Binned mass projected onto each absorber](geometry.png)

These are unsmoothed projected Gauss contributions. Compare rows within a column. Bin areas and crop limits differ between columns. Stripes can reflect node spacing. White cells can be unsampled or fall below the displayed scale. The apparent truncation at a grid face does not impose a physical boundary.

![Marginal redshift, adjacent score bins and conditional redshift ranges](evidence.png)

* **Narrow correlated structure is present in the sampled projections.** In B, as red log N goes from 17.2–17.4 to 18.0–18.2, the binned redshift median moves from about 3.25931 to 3.25951 in layout 1 and 3.25932 to 3.25952 in layout 2. The lower-right marks show the 16th, 50th and 84th percentiles within each 0.2 dex bin. The slight horizontal offsets separate the grids. A ridge can make the adaptive rule vulnerable. It does not alone explain why one side of a blue grid face remains untouched.
* **A missed flank has stronger support than a new, well-separated peak.** The lower-left panel restricts blue log N to 19.32–19.36, red redshift to 3.25940–3.25955 and red log N to 18.02–18.14. Across six adjacent blue-redshift bins of width 0.00005, layout 2’s best log scores are −452.64, −452.27, −451.99, −451.85, −451.83 and −451.84. Layout 1 has no final nodes in the first two bins of this strip. Maxima can occur at different coordinates within the strip. They cannot prove four-dimensional connectivity.
* **Smaller structures remain possible.** In the full redshift view, layout 2 finds a small contribution near 3.257. The entire recorded B mass outside redshift 3.25775–3.26125 is 0.00086 in layout 2 and below 0.000001 in layout 1. This observed outlying contribution cannot explain the 0.09864 gap. Another feature overlapping the same projection, or missed by both grids, remains possible.
* **A bookkeeping or endpoint error is disfavoured.** The [independent replay](../audit_reference.py) reproduced the reported decision, and the two quantile readouts differ much less than the final mesh discrepancy in redshift Q16. That check cannot show that the quadrature sampled every important region.

## 3. Scientific exposure

[Population counts, selection and denominators](population.md) · [Column intervals and downstream context](impact.md)

![Existing Method B chain warnings at fixed budget](population.png)

Only one deliberately selected case ran Gate R. None of the population warning counts estimates how often this mesh failure occurs. The earlier pilot has 128 sightlines, 320 components and five views per sightline. At S/N 20, 89/153 LLS, 37/131 sub-DLA and 18/36 DLA components warned on log N. The denominators for the left and right panels differ. Warnings can coexist with intervals covering the injected values, and larger systems have more coordinates that can warn.

## 4. Proposed critical experiment for PI approval

**Change only the order of two volume choices in layout 1.** This is a targeted causal check of the refinement policy on one already examined case. It cannot validate a reference or open Stage 2. PI approval is pending. No treatment branch has been implemented or run.

1. Use the archived trajectory as the paired control. Replay the original layout 1 with its original two regions and global quantile feedback. Check the ordered cells, scores and snapshots through B split 17,009 against the archive. Stop on a mismatch. Keep the existing support, weight rule, split axes, stopping criteria, fixed reporting cuts and quotas.
2. In the B volume queue only, exchange the initial *priority positions* of roots 3445 and 3450 with roots 3825 and 3827 respectively. The latter are equal nominal volume controls, split at B steps 17,010 and 17,020 in the archive. Exchange the complete priority keys, including the original tie-break index. Exchanging only the floating-point volumes could change the common prefix. Cell identities, physical volumes and node weights stay attached to the original cells. Leave all other choices to the same algorithm, including later feedback. Record the actual first split of each root. If either promoted root fails to open by split 17,020, report a failed intervention.
3. Inspect the same box masses, six score bins, red tail, regional log masses and all registered marginal quantiles. Check the causal predictions below at the original endpoint. Retain every outcome and stop. Do not use layout 2 as truth.

| Hypothesis | Discriminating outcome proposed in advance | What would count against it |
|---|---|---|
| Late discovery of a flank dominates the B discrepancy | The promoted pair recovers at least 0.04 scaled mass above the control, and the absolute B gap to archived layout 2 falls below 0.05. These cutoffs ask for about half the observed discrepancies. | The strip meets the sampling requirement below but the pair stays below 0.01, or it recovers while the B gap persists through offsetting losses elsewhere. |
| Axis-aligned integration of a narrow ridge remains limiting | Both previously empty bins acquire high scores, but integrated mass remains unstable or the red tail and other bins now dominate. | Opening just the two boxes yields the local and total response above without comparable new discrepancies elsewhere. This weakens a ridge-only explanation. |
| A distinct sub-mode accounts for the discrepancy | The full promoted pair gains at least 0.04 scaled mass versus control. Separately, a sampled trough lies between high bins on opposite sides of blue redshift 3.221 in the strip. | High scores continue across all six bins with no sampled trough and the recovered mass lies on the same flank. This weakens a **separate** peak explanation within this strip only. |

For this diagnostic, call the strip sampled only with at least 16 Gauss nodes per bin. Call a bin high if its best log score is within 3 of the best in the strip. Look for a trough only where two high bins bracket an interior bin at least 5 log units below both. These are falsification aids for this proposal. They cannot establish mode probabilities. A trough and a scheduling effect can coexist. A sparse strip leaves morphology inconclusive even if the mass response is large. Intermediate or inconsistent signals remain unresolved.

**Bounded cost.** One layout 1 replay, at most 2.4 million charged integration evaluations, half per region, plus the same 64 package checks. Reused prefix scores count against the cap. Use one worker and one numerical thread, at most 20 minutes. The original layout 1 took about 194 seconds. No retry. This leaves the original two-layout Gate R thresholds and its failure intact. Even a successful intervention cannot repair its earlier snapshots. Return to the PI before any new reference design, samplers, calibration or production changes.

## Reproduction

Run from this directory with Python 3.12, NumPy 2.3.5 and Matplotlib 3.11.2. The raw focal directory contains the saved summary and all four original NPZ partitions. The archived handoffs directory contains the earlier PR5-B-paired-605818d and PR5-B-resolve-605818d records. None of the scripts imports a GP scorer.

```sh
python ref_geometry.py /path/to/focal > replay.json
python figures.py /path/to/focal /path/to/figures
python tally_population.py /path/to/handoffs /path/to/tallies
python extract_stress.py /path/to/handoffs /path/to/tallies
```

Compare the replay with [geometry.json](geometry.json), which supplies the lower panels in the evidence and contribution plots. The population figure uses the archived CSV counts here. Score normalization, class thresholds and cut definitions match the [approved protocol](https://github.com/jibanCat/gp_dla_finder/pull/5#issuecomment-7769736194). The plots, attribution boxes, queue analysis and proposed falsification aids are retrospective additions.
