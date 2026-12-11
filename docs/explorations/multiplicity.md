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
