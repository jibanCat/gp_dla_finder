---
orphan: true
---

# How stable is the selected absorber count?

A stable winner can coexist with a large error in its model score. On the well-separated two-absorber mock below, every run selected M2. At 4,096 sampled pairs the median absolute error in ln Z₂ still ranged from **19 to 126 nats**. On a deliberately borderline pair, the estimated winner could change even when the error was below one nat.

## Reproduce the experiment

From a checkout with the package installed, run

```bash
python tools/explorations/multiplicity.py --repeats 64 --grid-sensitivity
```

The script creates four synthetic spectra, enumerates the M0, M1 and M2 scores on a small grid, then measures the error from inspecting a subset of M2 pairs. It prints median and 90th-percentile absolute errors, disagreements with the enumerated winner, accepted evaluations, and distinct pairs after caching symmetric likelihoods. It checks the batched Gaussian formula against the package likelihood for null, single and paired profiles.

## Which score is being estimated?

The mock has a rank-one Gaussian continuum, known independent Gaussian noise (σ = 0.19), Lyα Voigt absorption, and the DESI seven-tap kernel applied to the product of intrinsic transmissions. The instrument and mock use the same forward model. We reuse one continuum and noise draw for all four spectra. The base prior has 256 equal-mass atoms on 32 redshifts from 3.0 to 3.125 and eight log₁₀ N_HI values from 19.8 to 21.2. Injections lie within these ranges and can fall between grid points.

M0 is the null likelihood. M1 is the mean of the single-absorber likelihoods over all 256 atoms. For M2, the inherited component has M1 posterior weight $w_i$, and the new component has mass $1/N$ on atom $j$. With $A_{ij}$ indicating separation $|z_i-z_j|\geq 3000/c$, our exact discrete reference is

$$
Z_2 = \frac{1}{N}
      \frac{\sum_{ij} A_{ij} (w_i/N) L_{ij}}
           {\sum_{ij} A_{ij} (w_i/N)}, \qquad N=256 .
$$

The denominator conditions on admitted pairs. The outer $1/N$ reproduces the historical M2 count penalty. We keep it fixed while varying the number of sampled pairs so every budget estimates the same quantity. This is a controlled conditional score on the specified grid. The full Finder additionally has its trained continuum, production sampling prior, FILTER and stopping logic, and can score M3 and M4. The synthetic numbers here establish no survey performance or catalogue uncertainty.

## Convergence and selection

We select the largest $\ln Z_k + \ln P(M_k)$, with count prior (0.75, 0.20, 0.05). The margin is the difference between the largest and next-largest log joint. The second grid holds the atom count and binning interval fixed and moves the redshift nodes from the endpoints to bin midpoints. It is a different discrete prior.

| Injected components (z, log₁₀ N_HI) | Initial grid winner and margin (nats) | Midpoint grid winner and margin (nats) |
|---|---:|---:|
| Empty | M0, 130.663 | M0, 130.403 |
| (3.035, 20.65) | M1, 23.155 | M1, 15.884 |
| Add (3.0577, 20.30) to the single | M2, 0.431 | **M1, 1.003** |
| Add (3.094, 20.50) to the single | M2, 273.465 | M2, 268.553 |

The close pair was deliberately chosen to illustrate a small count margin. Even on the initial grid, halving the M2:M1 prior odds shifts the margin by −ln 2 and selects M1. A 64-draw disagreement count here describes integration variability on one fixed spectrum. Population error rates require an ensemble of independent sightlines.

| Pair sampler | Close pair, 256 proposals: median absolute ln Z₂ error / wrong winner out of 64 | Separated pair, 4,096 proposals: median absolute ln Z₂ error / mean distinct likelihood calls |
|---|---:|---:|
| Independent draws of both components | 0.368 / 20 | 24.187 / 513 |
| Full fresh grid, independent posterior partner per point | 0.099 / 1 | 21.374 / 519 |
| Scrambled Sobol points in both sampling coordinates | 0.099 / 1 | 21.372 / 624 |
| Sobol with a half-posterior, half-uniform partner proposal | 0.429 / 23 | 19.408 / 2,114 |
| Stratified posterior partners, full fresh grid per partner | 0.099 / 0 | 126.116 / 634 |

Every method starts with all 256 M1 likelihoods and one M0 likelihood, outside the pair budgets. A full fresh-grid pass with an independently drawn M1 partner is closest to the historical M2 sampling construction. The Sobol and independent alternatives change how the fresh grid is visited. The mixture proposal weights both numerator and denominator by the target-to-proposal ratio. The last method draws one partner per equal-probability stratum and sums over all fresh atoms for that partner. The program precomputes the pair table to score errors against an exact answer. The distinct-call counts model an ideal symmetric cache, and the proposal counts describe sampling work. Neither is a measured wall-time speedup.

On the close pair, the leading partner carries 98.0% of M1 weight and contributes 88.7% of the M2 numerator. Covering the fresh grid helps even at one 256-point pass. On the separated pair, an inherited atom with just **0.643% of M1 weight contributes 99.997% of the M2 numerator**. Spending the budget enumerating fresh atoms for only 16 partners easily misses it. The mixture explores more partners and takes four times as many distinct likelihood evaluations as the full-fresh-grid baseline for a modest median-error improvement. M1 effective sample sizes are about 1.0 and 1.3 in these two cases. That diagnostic alone does not identify the difficult integral.

## Decision for the next experiment

Choose a numerical tolerance for model **scores** separately from a tolerance for changes in the **winning count**. For count selection, retain multiple plausible counts for parameter refinement whenever independent integrations or prior/grid sensitivity checks reverse the winner. For a score tolerance, the separated-pair example motivates better partner proposals and explicit diagnostics for rare but influential pairs. The cost comparison to run next is equal distinct likelihood evaluations across independent spectra, varying S/N and separation, followed by M3/M4 and FILTER stops. These experiments live outside the Finder API and catalogue path.

## Can M1 guide a search under a fixed M2 prior?

The proposal pilot estimates the mean likelihood of the 27,840 admissible unordered pairs, each with equal prior mass before observing the flux. The M1 posterior guides the choice of pairs to evaluate. The historical score above and this Bayesian evidence use different pair weights. Their numerical values answer different questions.

![Two fixed spectra are sampled at equal cost by three proposals. A separate exact sum scores their errors and coverage of dominant pairs.](../_static/figures/proposal-pilot-workflow.png)

Both spectra use the same continuum and noise draw as the earlier experiment. The first absorber is at (3.035, 20.65). The near-tie injection places the second at **(3.0500, 20.30)**, which gives an exact M2-over-M1 log posterior odds of +0.0913 nat under the fixed pair prior. The separated injection uses (3.094, 20.50) and gives +279.2011 nats. The exact log M2 evidences are 53.461663 and 50.419703, respectively.

We compare uniform sampling without replacement with two hypotheses. First, choosing an anchor using M1 and sampling a valid partner might reduce error at fixed cost. This proposal reserves 20% uniform mass. Second, a broad pilot might find important regions that fixed M1 guidance misses. The adaptive arm spends 256 evaluations across ten redshift-band pairs and freezes its revised weights for 768 further evaluations. It reserves 20% uniform mass, assigns 40% to M1 guidance and 40% to the pilot estimate. Each paid pilot pair contributes its known likelihood once. Sampled pairs from the remainder are weighted by the inverse of their conditional inclusion probability. These weights target evidence on the linear scale.

| Spectrum | Proposal | Median absolute log error (nats) | 90th percentile (nats) | M2/M1 winner reversals / 32 | Misses of the dominant set / 32 |
|---|---|---:|---:|---:|---:|
| Near tie | Uniform | 2.203 | 7.344 | 20 | 20 |
| Near tie | Fixed M1 | 3.115 | 6.092 | 27 | 27 |
| Near tie | Adaptive | 0.471 | 1.486 | 25 | 3 |
| Separated | Uniform | 18.727 | 32.138 | 0 | 29 |
| Separated | Fixed M1 | 20.675 | 45.845 | 0 | 32 |
| Separated | Adaptive | 7.625 | 31.843 | 0 | 29 |

The dominant set is the smallest set of pairs carrying at least 90% of exact M2 evidence. A miss means the run sampled none of them. The scorer uses this information only after sampling. Ten pairs comprise the near-tie set. One pair carries 99.62% on the separated spectrum, although its two atoms carry just 0.643% and 0.000017% of M1 posterior mass.

Across 32 seeds per method and spectrum, every run used exactly 1,024 distinct M2 evaluations. Each spectrum also required one shared M0 and 256 shared M1 evaluations. Enumeration supplied the reference and a lookup table for repeatable cost-matched scoring. One seed per method and spectrum repeated the entire design with on-demand likelihoods and reproduced the selected pairs and estimates.

**Decision.** All three methods exceed the 0.25-nat target for 90th-percentile absolute log error on both spectra. Adaptation reduces this error by 76% versus fixed M1 on the near tie and misses its dominant set only 3 times in 32. The M1/M2 winner still changes across seeds, so retain both counts for refinement there. On the separated spectrum all runs select M2, even when they miss the pair carrying almost all the evidence. Adaptation improves the 90th percentile by less than 1% versus uniform there. These comparisons measure integration variability on two fixed spectra.

The next proposal to derive for PI review would condition the partner on the residual absorption after fitting an anchor, with broad coverage retained. A candidate must first recover rare partners at matched cost on the toy oracle. Absolute-evidence checks and prior-predictive simulation-based calibration are separate tests. The later continuous M1/M2 comparison will reuse a successful proposal for importance sampling and RJMCMC birth/death moves, compare both with nested sampling, and inform any extension to M3/M4 and FILTER.

To reproduce this pilot, run

```bash
python tools/explorations/proposal_pilot.py
```

## Does a dominant-set hit explain the error?

The following figures replay the 192 runs above. Each point in the first figure is a complete estimate at the 1,024-pair budget. The dashed line marks where the preferred count changes on the near tie. The second figure shows how quickly the exact evidence accumulates when pairs are ranked by contribution.

![Signed log-evidence errors by spectrum and proposal. Circles mark runs that sampled at least one pair in the dominant set. Crosses mark runs that missed them all.](../_static/figures/proposal-pilot-errors.png)

In the near-tie adaptive arm, 29 of 32 runs sampled at least one dominant pair. Among those 29, 17 exceeded the 0.25-nat tolerance and 22 reversed the M1/M2 ordering. Seven of the 12 runs inside the accuracy band reversed the ordering too. The exact M2 lead of 0.0913 nat is smaller than the evidence tolerance.

![Cumulative shares of exact M2 evidence. Ten pairs reach 90.63% on the near tie. One pair supplies 99.62% on the separated spectrum.](../_static/figures/proposal-pilot-concentration.png)

On the separated spectrum the adaptive proposal hit the dominant pair three times. The run that found it during the paid pilot had a signed log error of −0.00275 nat. The other two first found it in the second stage and had errors of +2.25 and +2.30 nats. A pair found in the pilot contributes its known value once. A pair sampled from the complement receives its inverse inclusion-probability weight.

To reproduce both figures with the package’s `plot` extra installed, run

```bash
python tools/explorations/plot_proposal_pilot.py docs/_static/figures
```

## Can the absorption left by one component predict its partner?

For each spectrum, the residual and control proposals use the same first-absorber distribution, half M1 posterior and half uniform over atoms. The control samples a uniformly chosen admissible partner. The residual arm favors single-absorber templates that would reduce the squared residual left by the first absorber. Both proposals reserve 20% of their mass for uniform pair draws. Every selected pair is then evaluated using its exact joint transmission and the normalized GP likelihood, with the approved inverse-inclusion weights and uniform M2 pair prior. [Equations and prespecified decision criteria](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7623316632)

| Spectrum | Partner proposal | Median absolute log error (nats) | 90th percentile (nats) | Dominant-set misses / 32 | M1/M2 winner reversals / 32 |
|---|---|---:|---:|---:|---:|
| Near tie | Matched uniform partner | 2.723 | 7.997 | 25 | 25 |
| Near tie | Residual | 2.110 | 2.994 | 0 | 21 |
| Separated | Matched uniform partner | 13.401 | 27.254 | 31 | 0 |
| Separated | Residual | 5.617 | 5.617 | 30 | 0 |

![Run-by-run signed log-evidence errors for both partner proposals and spectra, showing the accuracy band and hits on the dominant set.](../_static/figures/residual-partner-errors.png)

The residual arm reduced the 90th-percentile error by **62.6%** on the near tie and **79.4%** on the separated spectrum. Both gains pass the 25% relative threshold. Neither spectrum meets the 0.25-nat absolute target, and 30 misses on the separated spectrum exceed the allowed three. The earlier adaptive proposal still has the lowest near-tie error (1.486 nats). The residual arm has the lowest separated error among the five proposals tested.

The near-tie dominant set contains ten pairs. The residual design always includes the ninth-ranked pair, but includes the leading pair with probability only 2.42%. On the separated spectrum the dominant set is a single pair carrying 99.62% of the evidence. Its inclusion probability rises from 4.18% with the matched control to 16.77% with residual guidance. Even a hit requires at least 77.6% inclusion to have a chance of meeting the upper error tolerance on this spectrum under the fixed-size estimator.

![Partner probabilities for the two orientations of the separated spectrum’s leading pair. Given either endpoint, the residual favors log column density 20.4 at the other endpoint’s redshift. The exact pair has 20.6.](../_static/figures/residual-partner-columns.png)

For this diagnostic we used the exact sum to identify the strongest pair **after sampling**. Given either endpoint, 99.07% or 99.68% of the residual partner distribution falls at the other endpoint’s redshift. At that redshift, the proxy favors log column density 20.4. The exact leading pair needs 20.6, which receives only 0.11% or 0.98% of the full partner probability. These conditional probabilities apply to those two specified anchors. The near-tie leading pair also has a redshift mismatch, so broadening the column choice alone would address only part of the observed problem.

**Decision.** This version fails the prespecified advancement criteria. The conditional redshift and column results motivate testing those coordinates separately before advancing to a continuous model. Population calibration, RJMCMC, nested sampling and FILTER require further experiments.

The two arms ran 32 independent seeds on each of the two fixed fluxes, using 1,024 distinct live M2 evaluations each (131,072 total). The program checks every evaluated likelihood against the separate 55,680-entry two-spectrum oracle. It reports common M0/M1 setup, one-time residual template preprocessing, per-spectrum proposal setup including 55,680 directional proxy scores, and live sampling time separately. This discrete pilot pays for the full proposal table.

Run the benchmark and optionally regenerate both plots with the package’s `plot` extra installed.

```bash
python tools/explorations/residual_partner_pilot.py
python tools/explorations/plot_residual_partner_pilot.py docs/_static/figures
```

## What changes if the residual chooses the redshift but leaves the column open?

We kept the residual proposal's partner-redshift probabilities and divided each
redshift's mass equally among its eight admissible column densities. The M1
anchor mixture, 20% uniform pair component, uniform M2 prior and inverse
inclusion weights are the same as in the residual pilot. [Reviewed proposal and decision criteria](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7654457862)

We froze the proposal before consulting the existing two-spectrum oracle.
On the separated spectrum, the inclusion probability of the pair carrying
99.62% of the evidence rose from 16.77% to 100%. This cleared the necessary
77.58% inclusion bound for a hit to fall within the 0.25-nat tolerance.
On the near tie, inclusion of the largest contributor (21.81% of the exact
evidence) fell from 2.42% to 1.18%. The fourth-ranked pair became easier to
find, while inclusion of the ninth-ranked pair fell from 100% to 61.87%.

![Near-tie evidence share and inclusion by rank, and separated leading-pair inclusion under three proposals.](../_static/figures/column-spread-inclusion.png)

| Spectrum | P90 absolute log error, uniform partner | Original residual | Spread columns | Runs within 0.25 nat | Dominant-set misses | M1/M2 winner reversals |
|---|---:|---:|---:|---:|---:|---:|
| Near tie | 7.99668 | 2.99437 | 4.32425 | 2/32 | 7/32 | 26/32 |
| Separated | 27.25443 | 5.61669 | 0.00655 | 32/32 | 0/32 | 0/32 |

The three error columns are in nats. The last three columns apply to the new
proposal. Each run used 1,024 distinct on-demand M2 likelihoods. All 65,536
live values agreed with the scoring oracle within 10⁻⁹ nat in log likelihood.
The preflight read 55,680 cached oracle values and used zero new M2 calls.
The uniform-partner control was replayed from this table with its original
seeds for the relative-error comparison.

![Signed log-evidence errors for the column-spread proposal on both fixed spectra.](../_static/figures/column-spread-errors.png)

**Decision.** Spreading the columns passed the 25% relative-improvement
threshold on both spectra (45.92% and 99.98%) and the separated-pair miss
limit (0/32). It failed the near-tie absolute-error gate. Broadening the
column choice resolved the dominant-pair problem on the separated spectrum.
The near-tie result favors testing how the proposal ranks *pairs of redshifts*
before further tuning column probabilities. These runs vary the integration
seed on two fixed fluxes. Generalization and calibration require new spectra.

To reproduce the trial and its figures, run

```bash
python tools/explorations/column_spread_pilot.py
python tools/explorations/plot_column_spread_pilot.py docs/_static/figures
```

The default builds the scoring oracle separately. An existing matching
two-spectrum table may be supplied with `--oracle-cache PATH`. Use
`--preflight-only` with the trial script to report the inclusion diagnostics
before running the new arm.

## Does multiplying the templates help on blended absorption?

The previous proposal added two single-absorber flux decrements. The new
proposal scores the product of the two individually broadened transmissions
under the same pixel noise. This changes the approximate ranking when their
absorption overlaps. We retained the M1-guided anchor mixture, equal sharing
across eight partner columns per redshift and 20% uniform exploration. The
uniform M2 prior and inverse-inclusion estimator use the exact normalized GP
likelihood with the intrinsic transmissions multiplied before convolution.
[Approved equations and analytical screen](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7673917829)

We froze each proposal before scoring it against the cached oracle. We ranked
the 435 redshift pairs by total proposal mass over their 64 column combinations.
On the near tie, the block containing the largest contributor moved from rank
80 to 2. Its individual inclusion rose from 1.18% to 35.45%. The second-largest
contributor's block moved from rank 5 to 56, yet its individual inclusion rose
from 1.67% to 17.04%. Block rank measures aggregate proposal mass, while
inclusion measures the chance of evaluating one particular column combination.

![Redshift block rank and pair inclusion for the smallest sets carrying at least 90% of the exact evidence.](../_static/figures/product-partner-inclusion.png)

With the additive proposal, eight of the ten leading pairs would each exceed
the upper tolerance on their own if drawn. The upper bound on single-run
success was 20.97%. With the product proposal, none of those ten individually
exceeded the upper tolerance. The analytical screen was inconclusive on both
spectra, so we ran the approved live comparison.

| Spectrum | Additive P90 | Product P90 | Product median | Within 0.25 nat | Dominant-set misses | M1/M2 reversals |
|---|---:|---:|---:|---:|---:|---:|
| Near tie | 4.32425 | 1.00301 | 0.48719 | 8/32 | 0/32 | 18/32 |
| Separated | 0.00655 | 0.00658 | 0.00337 | 32/32 | 0/32 | 0/32 |

P90 and median refer to the absolute log-evidence error in nats. Both designs
spread the columns. Counts in the last three columns describe the product
proposal. Each run evaluated 1,024 distinct pairs. The new arm used 65,536
live likelihoods in total and matched the offline reference within 10⁻⁹ nat
per log likelihood. The original uniform-partner control was replayed with
its original seeds. The new arm uses seed vectors `[6062, case_id, 3, rep]`.

![Signed log-evidence errors for the 64 product-proposal estimates and the tolerance band.](../_static/figures/product-partner-errors.png)

**Decision.** The product proposal reduced P90 relative to the uniform-partner
control by 87.46% on the near tie and 99.98% on the separated spectrum. The
separated leading pair retained 100% inclusion. The near-tie P90 still exceeds
0.25 nat. All 32 near-tie runs sampled at least one dominant pair, while 24
missed the accuracy band. This result supports improving the treatment of
overlap and leaves reliable integration across several peaks unresolved.

The toy calculation builds a dense 256 by 256 proxy matrix per spectrum for
27,840 admissible unordered pairs. In one local run, the product proposal took
1.33 ms for the shared quadratic term and 6.98 and 4.62 ms to build the two
proposals. Peak traced allocations were 3.76 MiB during proposal construction.
These timings exclude the shared M0/M1 inputs, the offline reference, ranking
diagnostics and exact sampling. They depend on the local numerical libraries.

Run the numerical report or regenerate both plots using the plotting extra.
Each command runs the experiment independently.

```bash
python tools/explorations/product_partner_pilot.py
python tools/explorations/plot_product_partner_pilot.py docs/_static/figures
```

Both commands accept `--preflight-only` to skip live sampling and
`--oracle-cache PATH` for the matching two-spectrum reference used by the
column-spread pilot. With no cache each command enumerates a separate scoring
reference.

## Does summing every column in four redshift blocks improve accuracy?

On the near tie, the best observed P90 absolute log-evidence error fell
from **1.00301 to 0.44153 nats**. Both ways of choosing four blocks still
miss the 0.25-nat target. The separated spectrum remained within tolerance
in all replays.

Each of the 435 admissible redshift pairs defines a block of 64 column
combinations. H3-A ranks blocks by the sum of H1 proposal probabilities.
H3-B sums the exponentiated product scores before conditioning on an anchor
or spreading column mass. We break ties by increasing redshift tuple.
Each design includes all 256 pairs from the top four blocks exactly once
and draws 768 distinct pairs from the complement. The two designs use the
same H1 proposal on their respective complements, with inclusion probabilities
rescaled and capped at one. All weights use the actual inclusion probabilities.
The target remains the mean normalized likelihood over 27,840 unordered
pairs. [Approved block experiment](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7674155661)

![Evidence shares, block ranks and pair inclusion probabilities for the leading contributors.](../_static/figures/block-inclusion.png)

The four blocks account for **48.58%** of near-tie evidence under A and
**68.02%** under B. On the separated spectrum the shares are 99.6544% and
over 99.9999%. Near-tie contributor 2 alone carries **19.82%**. Its block
ranks 56th under A and sixth under B. Both leave it to the weighted remainder.
Its inclusion probability falls from 17.04% under H1 to 14.23% under A and
13.77% under B. B also leaves contributors 7 and 10 to the remainder, while
A includes both with certainty. Covering more total mass can still leave
substantial uncertainty in the remaining sum.

The [tail bound](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7673917829)
was inconclusive on both spectra. The [individual contribution check](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7623316632)
settled the near tie. Whenever contributor 2 is drawn, its weighted term
alone is 1.3935 (A) or 1.4400 (B) times the entire exact evidence. The upper
limit is 1.2840 and every other term is nonnegative. The chance of that
failure alone exceeds 10% in each design. We therefore skipped fresh live
trials and used the existing oracle to replay the same sampling procedure.

| Spectrum | Design | Median | P90 | Within 0.25 nat | M1/M2 reversals |
|---|---|---:|---:|---:|---:|
| Near tie | H1 | 0.48719 | 1.00301 | 8/32 | 18/32 |
| Near tie | H3-A | 0.21399 | 0.44153 | 17/32 | 20/32 |
| Near tie | H3-B | 0.33102 | 0.76220 | 7/32 | 19/32 |
| Separated | H1 | 0.00337 | 0.00658 | 32/32 | 0/32 |
| Separated | H3-A | 0.00346 | 0.00885 | 32/32 | 0/32 |
| Separated | H3-B | 6.48 × 10⁻¹¹ | 1.67 × 10⁻¹⁰ | 32/32 | 0/32 |

Median and P90 refer to absolute log-evidence errors in nats. Each replay
included at least one pair from the smallest set carrying 90% of the evidence.
Both H3 designs cleared the relative improvement threshold of 25% against the
uniform-partner control on both spectra. The near-tie reductions were 94.48%
and 90.47%. The separated dominant-pair miss count was zero for each design.
The exact near-tie log odds favor M2 by only 0.0913 nat, so meeting the
0.25-nat target can still leave the wrong winner.

![Signed log-evidence errors from each replay. The separated panel uses a finer scale.](../_static/figures/block-errors.png)

**Reproduction.** We froze the designs before accessing the 55,680 cached
log likelihoods. Each estimate uses 1,024 distinct entries. The proxy still
scores the entire toy grid. Stream vectors are `[6062, case_id, arm_id, rep]`
with arm IDs 0, 3, 4 and 5 for the uniform-partner control, H1, H3-A and
H3-B. Replaying H1 recovered all 64 previous live errors. These two fixed
spectra test numerical integration. They cannot establish calibration or
predict runtime on a continuous search.

```bash
python tools/explorations/block_pilot.py
python tools/explorations/plot_block_pilot.py docs/_static/figures
```

Each command builds a separate offline oracle by default. Pass
`--oracle-cache PATH` to reuse a matching table or `--preflight-only` to
skip the replays and report inclusion diagnostics. The plotting command
writes only the inclusion figure in that mode.

## Does a wider cutoff or a different ranking protect the second pair?

**Eight blocks passed the replay on both fixed spectra.** Using the same
product ranking with four blocks gave a near-tie P90 absolute log-evidence
error of 0.76220 nats. With eight blocks the P90 fell to 0.02144, all 32
estimates were within 0.25 nat and none reversed the M1/M2 decision.
We chose this sensitivity test after seeing the original ranks on these
spectra. Independent sightlines are needed to measure generalization.
[Approved rankings and allocation](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7674607163)

Each design uses 1,024 distinct pairs and the same H1 proposal to sample
the complement. H3-B ranks blocks by summing exponentiated product scores.
The other arms change one choice each relative to H3-B.

- **H3-B8** retains the ranking and sums eight complete blocks, leaving 512
  draws for the complement. All ten leading near-tie pairs fall within the
  first six blocks. The eight blocks contain 97.96% of the evidence.
- **H4** keeps four blocks and includes rank-one continuum covariance in
  scoring the product of individually broadened templates. Pair 2 moves
  from block rank 6 to 2. Pairs 7 and 10 remain in block 5. The four
  blocks contain 86.55% of near-tie evidence.
- **H2** keeps four blocks and uses the M1 posterior to score a proposed
  blend. Each candidate pair has a column-weighted mean redshift and the
  log of its summed linear column. Gaussian kernels of one grid step in
  each coordinate compare these values to the M1 atoms. Total columns can
  extend beyond the M1 grid. The four blocks contain 62.42% of near-tie
  evidence. On the separated spectrum the dominant block ranks 116th,
  so the weighted remainder has to recover almost the entire integral.

![Block ranks and inclusion probabilities, with the second contributor highlighted and selected evidence shares for both spectra.](../_static/figures/ranking-inclusion.png)

All rankings use increasing redshift tuples to break ties. The M2 target
remains uniform over 27,840 admissible unordered pairs. The exact likelihood
uses the normalized GP and convolution of the product of intrinsic
transmissions. The dominant-set tail bound was inconclusive throughout.
H2 leaves near-tie pair 2 in block 5 with 13.84% inclusion. Whenever
included, its weighted term alone contributes 1.433 times the exact
evidence, ruling out 90% single-run reliability at this tolerance.

| Spectrum | Design | Median | P90 | Within 0.25 nat | Dominant-set misses | M1/M2 reversals |
|---|---|---:|---:|---:|---:|---:|
| Near tie | H3-B | 0.33102 | 0.76220 | 7/32 | 0/32 | 19/32 |
| Near tie | H3-B8 | 0.01782 | 0.02144 | 32/32 | 0/32 | 0/32 |
| Near tie | H4 | 0.08377 | 0.24979 | 28/32 | 0/32 | 9/32 |
| Near tie | H2 | 0.20099 | 0.82658 | 17/32 | 0/32 | 17/32 |
| Separated | H3-B | 6.48 × 10⁻¹¹ | 1.67 × 10⁻¹⁰ | 32/32 | 0/32 | 0/32 |
| Separated | H3-B8 | < 10⁻¹² | < 10⁻¹² | 32/32 | 0/32 | 0/32 |
| Separated | H4 | 6.47 × 10⁻¹¹ | 1.33 × 10⁻¹⁰ | 32/32 | 0/32 | 0/32 |
| Separated | H2 | 0.11289 | 0.12459 | 29/32 | 3/32 | 0/32 |

The median and P90 are absolute log-evidence errors in nats. The separated
H3-B8 errors are indistinguishable from zero in this calculation.
H4 passes the empirical P90 rule by a narrow margin. Linear interpolation
between the 28th and 29th ordered near-tie errors (0.23417 and 0.25153)
gives 0.24979. Four individual estimates still exceed 0.25. The three
separated H2 misses underestimate log evidence by about 4.28 nats each.

![Signed replay errors and model reversals. The separated panel uses a symmetric logarithmic axis to show H2 misses and small errors together.](../_static/figures/ranking-errors.png)

All three new designs reduced P90 by at least 25% against the matched
uniform-partner control on each spectrum. The near-tie gains were 99.73%
for H3-B8, 96.88% for H4 and 89.66% for H2. Each design met the limit of
three separated misses. H3-B8 and H4 passed the 0.25-nat P90 threshold
on both spectra. H3-B8 is the stronger candidate for live confirmation.

**Cost and reproduction.** Freeze the rankings before opening the oracle.
The recorded experiment reused 55,680 cached log likelihoods and made zero
live M2 calls. Random streams use `[6062, case_id, arm_id, rep]` with IDs 0,
5, 6, 7 and 8 for the matched control, H3-B, H3-B8, H4 and H2 respectively.
H3-B8 reuses H3-B scores. H4 adds 27,840 GP proxy scores per spectrum.
H2 shares 27,840 × 256 kernel values between spectra and applies a different
M1 posterior to each. The report times these costs separately. The full
proxy tables and block sums are specific to the toy grid.

```bash
python tools/explorations/ranking_pilot.py
python tools/explorations/plot_ranking_pilot.py docs/_static/figures
```

Without a cache each command enumerates an offline reference. Both accept
`--oracle-cache PATH` for the same two-spectrum NPZ as the four-block pilot.
Use `--preflight-only` for the screen and inclusion diagnostics without
replaying draws. The plot command then writes only the inclusion figure.

## Do eight blocks work on independent sightlines?

**H3-B8 and H4 passed both geometries.** The eight-block product ranking
(H3-B8) had the lowest observed P90 absolute log-evidence error on both.
It also produced the largest single error of the two finalists.
[Approved live and fresh tests](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7675302870)

**Live confirmation.** On the original two spectra, H3-B8 and H4 each
ran 32 seeds per spectrum and evaluated 1,024 distinct pairs per run.
All 131,072 on-demand log likelihoods and 128 signed errors matched the
cached replay exactly on this system, within the 10⁻⁹-nat requirement.
The selected IDs matched the previous revision. These checks exercise the
on-demand likelihood path at the original fluxes.

**Independent draws.** We kept the two injection geometries and drew a new
continuum coefficient and pixel noise for each of 64 sightlines. We retained
all 32 per geometry and froze one draw per method on every flux before
computing any fresh exact M2 values. Each method used the same 1,024-pair
budget. The reference enumerated all 27,840 admissible unordered pairs
per sightline, or 1,781,760 exact log likelihoods shared across methods.
The uniform M2 prior and joint convolution in the likelihood are unchanged.

The close geometry uses the original near-tie injection. Its new exact
M2-over-M1 log posterior odds range from −4.46 to +6.11 nats. The oracle
favored M2 over M1 on only 11 of those 32 spectra despite two injected
absorbers. A reversal below means disagreement with the oracle's M1/M2
ordering. The two decisions can agree even when both favor M1
for a two-absorber injection.

| Geometry | Method | Median | P90 | Within 0.25 nat | D90 misses | M1/M2 reversals |
|---|---|---:|---:|---:|---:|---:|
| Close | Uniform partner | 2.90969 | 6.21258 | 1/32 | 23/32 | 7/32 |
| Close | H3-B | 0.12673 | 0.56535 | 23/32 | 0/32 | 1/32 |
| Close | H3-B8 | 0.00514 | 0.11263 | 31/32 | 0/32 | 0/32 |
| Close | H4 | 0.08552 | 0.20266 | 30/32 | 0/32 | 0/32 |
| Separated | Uniform partner | 0.14718 | 6.04585 | 19/32 | 4/32 | 0/32 |
| Separated | H3-B | 2.80 × 10⁻⁸ | 1.53 × 10⁻⁶ | 32/32 | 0/32 | 0/32 |
| Separated | H3-B8 | 1.85 × 10⁻¹³ | 7.58 × 10⁻¹⁰ | 32/32 | 0/32 | 0/32 |
| Separated | H4 | 2.20 × 10⁻⁸ | 1.08 × 10⁻⁶ | 32/32 | 0/32 | 0/32 |

Median and linearly interpolated P90 are absolute log-evidence errors in
nats. A D90 miss means the sample contains none of the smallest set of
pairs carrying at least 90% of exact evidence. On close pairs, H3-B8 and
H4 reduced P90 by 98.19% and 96.74% versus the matched uniform-partner
control. Both also exceeded the 25% improvement threshold on separated
pairs and had zero separated misses against a limit of three. H3-B failed
the close-geometry P90 limit of 0.25 nat.

![Signed errors for one estimate on each independent spectrum. Crosses indicate dominant-set misses.](../_static/figures/fresh-errors.png)

**The remaining failure.** On close replicate 12 (zero-based), H3-B8
overestimated log evidence by 1.59619 nats. Pair ID 13578 carried 3.345%
of the exact evidence. Its block ranked ninth, just outside the eight
complete blocks. It was drawn with inclusion probability 0.8434%, so its
weighted contribution alone was 3.966 times the entire exact evidence.
H4 ranked the same block second and had a signed error of −0.13130 on
this spectrum. H4's own two failures occurred on replicates 14 and 15
(+0.38393 and −0.32218 nats). One draw per flux mixes variation across
sightlines with integration noise. It cannot establish a failure probability
for a specific spectrum or validate posterior calibration.

![Median, P90 and tolerance counts for repeated integration at fixed flux and independent fresh sightlines.](../_static/figures/fresh-comparison.png)

**Reproduction.** The fixed draws use the prior pilot's seed vectors.
For geometry index `g` (0 close, 1 separated) and replicate `r` (0 through
31), use `[6063, g, r]` for the continuum and noise, and
`[6064, g, arm_id, r]` for integration. Arm IDs are 0, 5, 6 and 7 in table
order. Run the numerical experiment once and plot from its summary.

```bash
python tools/explorations/fresh_pilot.py --output results.npz
python tools/explorations/plot_fresh_pilot.py results.npz docs/_static/figures
```

The first command builds the fixed reference separately unless given
`--oracle-cache PATH` for the original two-spectrum NPZ. Add
`--save-fresh fresh.npz` to save the new oracle, mock fluxes, M1 log
likelihoods, pair indices, selected IDs and inclusion probabilities.
The fresh oracle batches 64 fluxes per convolved profile. The proposals
also score the entire toy grid. These costs limit what can be inferred
about speed on a continuous search.

## Does the GP ranking control large errors at eight blocks?

**H4-B8 is the candidate to validate independently.** On the same 32 close
spectra, H3-B8 exceeded 0.25 nat in 113 of 8,192 draws. All 113 errors were
positive and 23 exceeded 1 nat. H4-B8 had no observed exceedances, with a
maximum absolute error of 0.21335 nat. Both agreed with the exact M1/M2
ordering throughout. The repeated draws characterize integration noise on
these spectra. Only two absorber configurations were injected.
[Approved design and equations](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7741856544)

**What varies.** Cross two rankings of the product of individually broadened
templates with two cutoffs. The product score uses the mean continuum and
pixel noise. The GP score also marginalizes the rank-one continuum, including
the covariance determinant. Each redshift pair spans 64 column combinations.
Complete four blocks (256 pairs) or eight (512 pairs), then sample 768 or
512 distinct remaining pairs with the same H1 rule. The first-order
inclusion probabilities are recomputed on each complement. The tie break,
M1 proposal inputs, uniform prior over 27,840 unordered pairs and normalized
likelihood with one joint convolution of the intrinsic product stay fixed.

**Close pairs.** Each row pools 256 independent integration seeds on each of
32 fixed spectra. Signed errors are estimated minus exact log evidence in
nats. The mean estimates log bias on this panel. P90 and P99 use linear
interpolation of absolute errors. Counts use strict absolute thresholds.
A reversal compares estimated with exact posterior odds, including count
priors, and is shown by direction from exact to estimated.

| Method | Mean | P90 | P99 | Min | Max | >0.25 | >1 | M1 to M2 | M2 to M1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H3-B | −0.068212 | 0.56697 | 1.24609 | −1.43841 | +2.17772 | 2,506 | 229 | 121 | 203 |
| H3-B8 | −0.009076 | 0.12412 | 0.34967 | −0.19450 | +2.26188 | 113 | 23 | 0 | 0 |
| H4 | −0.012319 | 0.20423 | 0.44738 | −0.42377 | +1.59347 | 489 | 7 | 98 | 150 |
| **H4-B8** | **−0.000168** | **0.01644** | **0.05472** | **−0.02706** | **+0.21335** | **0** | **0** | **0** | **0** |

At either cutoff, changing to the GP ranking lowered P99. At either ranking,
eight blocks lowered P99. The largest product error actually grew when
moving from four to eight blocks. Increasing the cutoff leaves fewer slots
for the remaining pairs. In the separated group every method stayed within
0.25 nat and preserved the ordering for all 8,192 draws. The largest
absolute error across the separated group was 0.003595 nat.

![Signed log errors and absolute percentiles for the four designs in both geometries.](../_static/figures/factorial-tails.png)

**Where the failures occur.** Sightline IDs start at zero within each
geometry. For the original H3-B8 outlier on close sightline 12, 44 of 256
replays exceeded 0.25 nat, including three above 1 nat. The earlier H4
outliers on 14 and 15 had 57 and 54 exceedances respectively. H4-B8 had
zero on each. The four-block methods reversed the ordering only on 7, 17
and 22. On 17 the exact M2-over-M1 log odds were −0.02910 nat. H4 reversed
98 times despite every error staying within 0.25 nat. The largest H4-B8
error there was +0.02754 nat, close to the decision boundary.

![Counts of errors above each threshold and reversals by close sightline and method.](../_static/figures/factorial-sightlines.png)

**Why the tail changed.** For an included pair divide its exact share of
the likelihood sum by its first-order inclusion probability. This gives
its contribution as a fraction of the entire exact evidence. Each pair's
expected contribution equals its true share. Taking the logarithm can
produce negative mean error by concavity, even when every large error is
positive. A finite sample mean can have either sign.

In all 23 H3-B8 draws above 1 nat, the largest selected contribution came
from a pair in a block that H4-B8 sums completely. These eight combinations
account for the observed maxima within those draws. Several contributions
can add up to an extreme error. The rankings were frozen before scoring.

| Close ID | Pair ID | Product rank | GP rank | H3-B8 inclusion | Draws as largest term above 1 nat |
|---:|---:|---:|---:|---:|---:|
| 1 | 15203 | 9 | 4 | 3.5359% | 2 |
| 11 | 13745 | 16 | 6 | 0.7316% | 2 |
| 11 | 13746 | 16 | 6 | 0.7316% | 3 |
| 12 | 13578 | 9 | 2 | 0.8434% | 3 |
| 22 | 13565 | 11 | 6 | 0.9229% | 5 |
| 22 | 15202 | 9 | 4 | 1.0897% | 2 |
| 22 | 15203 | 9 | 4 | 0.8324% | 3 |
| 31 | 11844 | 9 | 7 | 1.0253% | 3 |

On 22, pair 15203 carried 7.2710% of the exact sum. Moving from four to eight
product blocks reduced its inclusion from 1.2164% to 0.8324%. Its contribution
when selected rose from 5.98 to 8.74 times the entire evidence. The GP score
ranked that block fourth. On 11, the GP score placed pair 13745 in block six,
where only the larger GP cutoff guaranteed inclusion. A residual risk remains
on 23. H4-B8 ranked pair 13746 ninth. Its share was 0.1822% and its inclusion
0.7538%. Both hits produced errors above +0.21 nat.

**What to test next.** Freeze H4-B8 and H3-B8 for an independent holdout
with new injection geometries and noise. Retain every spectrum, including
close odds. Report conditional tails and reversals as well as pooled
errors. Repeated seeds on one flux cannot establish a population failure
rate. Keep the cutoff fixed for this validation. If new failures concentrate
just outside it, consider choosing the cutoff using only pre-draw proxy
information, with a protected complement budget and recomputed positive
inclusions. No adaptive rule was fitted here.

**Reproduction.** Supply the earlier `fresh_pilot.py --save-fresh fresh.npz`
archive. Without that file, rebuild it using the preceding experiment first.
Only rebuilding the reference requires exact likelihoods. The factorial
replay freezes 65,536 sets of 1,024 IDs before opening the saved M2 table.
Its 67,108,864 selected-pair lookups cost zero new exact M2 calls. Individual
seeds use `[6065, g, arm_id, r, s]` with geometry 0 or 1, arm IDs 5, 6, 7
and 9 in table order, sightline 0 through 31, and seed 0 through 255.
Each proposal still scans the full toy grid. Measure setup separately
before drawing conclusions about continuous search speed.

```bash
python tools/explorations/factorial_pilot.py fresh.npz factorial.npz --csv counts.csv
python tools/explorations/plot_factorial_pilot.py factorial.npz docs/_static/figures
```

[Per-sightline diagnostics (CSV)](../_static/factorial-sightlines.csv)
include counts out of 256 for both geometries. The two signed 1-nat columns
sum to the absolute exceedance count. The `peak_*` columns describe the
largest possible individual inverse-inclusion term across the grid, even
if that pair was never selected. The NPZ additionally records the largest
selected pair ID per draw under `drawn_peak`.

## Independent holdout protocol

**Locked before generation.** Use the
[approved holdout](https://github.com/jibanCat/gp_dla_finder/pull/6#issuecomment-7763769169)
and both eight-block methods from
[the factorial pilot](https://github.com/jibanCat/gp_dla_finder/commit/21d3ddd80b2ca46d0a722686bf4f678ae3d19ad8).
Retain all spectra. Never select by exact evidence. Only the two proxy rankings
differ. Each completes 512 pairs and draws 512 more with the existing H1
complement, tie break and inclusion correction. Keep the original likelihood,
uniform admissible-pair prior and count priors. Freeze all 65,536 sets of IDs
before scoring. No tuning, new cutoffs, adaptation or optional stopping.

The following lists specify every random stream using NumPy's default PCG64.
Use 32 independent sightlines per cell, indexed by `r` from 0 through 31.
Within each cell `g`, use `default_rng([6066, g, r])` to draw, in order, a
uniform redshift gap in the stated interval, a uniform lower redshift from
3.0 to 3.125 minus the gap and `integers(2)` for the stronger component's
side (0 lower, 1 higher). The strong log column is 20.65 in every cell.
These are stratified injections with log columns in dex relative to 1 cm⁻².

| g | Cell | Gap interval | Weak log column |
|---:|---|---|---:|
| 0 | Close comparable | 0.013 to 0.023 | 20.55 |
| 1 | Close unequal | 0.013 to 0.023 | 20.15 |
| 2 | Separated comparable | 0.045 to 0.080 | 20.55 |
| 3 | Separated unequal | 0.045 to 0.080 | 20.15 |

Use `[6067, g, r]` for the independent continuum and pixel noise. For the
256 integration seeds `s` from 0 through 255, use `[6068, g, arm_id, r, s]`
with 6 for H3-B8 and 9 for H4-B8. Validate the normalized Gaussian score
independently at pair IDs 0, 9280, 18560 and 27839 on every spectrum.

**Primary gate.** For each method require P90 absolute log-evidence error
at most 0.25 nat in each of four cells, pooling 32 × 256 draws per cell
with linear quantile interpolation. Compare means of signed errors, P99,
absolute exceedances above 0.25 and 1 nat and posterior ordering reversals
by sightline and cell. Trace every error exceeding 1 nat and every reversal.
If the methods trade off across cells, retain both for PI review. Only the
128 spectra provide independent tests of new injections. Report timings
separately from the exact pair budget.

## Does the ranking transfer when positions and column contrast change?

[Both methods and all random streams were frozen](https://github.com/jibanCat/gp_dla_finder/commit/ea876e55485d1265ab1c5b47579c54ebc71dc020)
before generating the 128 independent spectra. H4-B8 met the primary
criterion in all four cells. H3-B8 failed both close cells. For each row,
the mean is signed, the percentiles and thresholds use absolute log-evidence
error in nats and the reversal counts compare the estimated and exact
M1/M2 ordering. Each row pools **32 sightlines** with 256 integration
seeds each. The integration seeds measure conditional variability.

| Geometry | Ranking | Mean | P90 | P99 | >0.25 | >1 | M1 to M2 | M2 to M1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Close comparable | H3-B8 | −0.13909 | 0.60229 | 2.49029 | 2,536 | 528 | 65 | 103 |
| Close comparable | H4-B8 | −0.00757 | 0.09779 | 0.46262 | 158 | 12 | 8 | 0 |
| Close unequal | H3-B8 | −0.11269 | 0.41743 | 3.00174 | 1,244 | 277 | 32 | 206 |
| Close unequal | H4-B8 | −0.00109 | 0.02349 | 0.05991 | 28 | 0 | 6 | 0 |
| Separated comparable | H3-B8 | +2.39e−9 | 7.33e−9 | 3.21e−6 | 0 | 0 | 0 | 0 |
| Separated comparable | H4-B8 | +1.65e−10 | 4.34e−9 | 6.04e−7 | 0 | 0 | 0 | 0 |
| Separated unequal | H3-B8 | −1.72e−10 | 4.56e−11 | 5.11e−8 | 0 | 0 | 0 | 0 |
| Separated unequal | H4-B8 | +5.12e−13 | 1.27e−11 | 9.57e−11 | 0 | 0 | 0 | 0 |

![Signed ranges, absolute percentiles, exceedance counts and ordering reversals in the four holdout cells.](../_static/figures/holdout-tails.png)

**Which pairs matter?** On close unequal sightline 13, pair 16304 carries
45.82% of the evidence. Its product block ranks tenth. With 0.710% inclusion
it can contribute 64.58 times the entire exact evidence in one draw.
The signed errors range from −3.002 to +4.178. GP ranking puts that block
first, so the pair always contributes its exact share.

**Where does the GP ranking still fail?** All 186 H4-B8 errors outside
the tolerance were positive. All 12 above 1 nat came from close comparable
sightlines 10, 14, 16 and 28. The largest selected term came from block
9 ten times and block 10 twice. On sightline 16, seed 160, pair 21596
carries 2.674% with 0.6855% inclusion. Its weighted term is 3.901 times the
exact evidence. The +1.585 nat error still leaves the exact M1 lead of
1.942 nats intact. The 14 reversals instead occur on comparable 4 and 6
and unequal 2 and 11, all close. Three involve a largest term from rank
15. Even the pooled gate can hide conditional failures. Close comparable
sightline 2 has H4-B8 P90 of 0.363 nat with 27 exceedances in 256 draws.

![Each close sightline with its exact log odds and separate counts of large errors and reversals.](../_static/figures/holdout-sightlines.png)

[Per-sightline CSV](../_static/holdout-sightlines.csv) has 256 rows,
one for each sightline and method. Peak fields refer to the largest
possible inverse-inclusion contribution, including unsampled pairs.
[Event CSV](../_static/holdout-events.csv) has one row per draw with
absolute error above 1 nat or a reversal, counting overlaps once.
Each of the 1,168 rows records the largest weighted contribution drawn
and the largest exact share missed, with both designs' block ranks
and inclusion probabilities. Shares and probabilities are fractions.
Sightline, seed and pair IDs start at zero, block ranks at one.

### Cost, checks and interpretation

The shared oracle evaluated 3,563,520 exact M2 scores in 1.148 s by
reusing each convolved profile across all fluxes. The two methods replayed
67,108,864 selected IDs at 1,024 distinct pairs per draw. An independent
reconstruction matched all IDs and reversals and reproduced every signed
error within 2.1e−12 nat. The 512 additional dense Cholesky checks agreed
within 6.83e−13 nat. The audit shares atomic profiles and the instrumental
kernel with the simulator.

On one single-threaded arm64 run, shared simulation, templates and M0/M1
took 40.7 ms, and shared block and product preprocessing took 9.0 ms.
Medians per sightline were 2.008 ms for common H1 weights, then 0.593 ms
for product ranking and allocation or 17.482 ms for GP ranking and
allocation. Median total construction times calculated per sightline were
2.589 and 19.480 ms respectively. Median sampling times per draw, including
checks, were 0.470 and 0.477 ms. Timings exclude disk I/O from the timed
sections. The batched oracle timing cannot predict online latency.

For scale, the separate NumPy M1 benchmark below used 1,105 usable pixels,
a trained rank-30 model and synthetic flux. The median low-rank density
component took 0.189 ms per call and the Voigt component took 0.041 ms.
Both proposal designs still construct a dense pair table. H4-B8 also
scores 27,840 proxy profiles with a rank-one GP. Evaluating a realistic
GP for each candidate could dominate the saved exact calls. At eight
columns per absorber a complete redshift triple costs 512 evaluations
and a quadruple costs 4,096. The finite grid is a validation tool.

**PI checkpoint.** Retain H4-B8 as the fixed reference. The concentration
of large errors just outside the cutoff motivates a future comparison of
fixed and adaptive coverage. Any new rule needs its own mathematical
review and independent spectra. These targeted injections do not measure
prior-predictive calibration or catalogue accuracy.

### Reproduce the holdout

Use the package with its `plot` extra. The run used Python 3.12.16,
NumPy 2.2.6, SciPy 1.18.1 and single-threaded OpenBLAS. Use a new output
directory on the first run. Use `--replay` with the first command to reuse
existing selection and oracle archives. Timings remain in `selected.npz`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -W error::RuntimeWarning tools/explorations/holdout_pilot.py holdout
python tools/explorations/check_holdout.py holdout/selected.npz holdout/oracle.npy
python tools/explorations/plot_holdout_pilot.py holdout/summary.npz docs/_static/figures
python tools/benchmark.py --backend numpy --samples 10000 --repeats 5 --component-repeats 200
```
