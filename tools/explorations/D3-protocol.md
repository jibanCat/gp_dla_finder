# D3 | Frozen numerical experiment for PR #5

Registered before replaying the previously observed P0 pilot, creating P1
or drawing any D3 integration batch. Parent
`605818d1adf72f40800504cd9c3fdb212a4e3f42`. One deliberately selected
sub-DLA + LLS mock, baseline M2-0001-S20 (1,370 pixels).
Use the [reviewed proposal](https://github.com/jibanCat/gp_dla_finder/pull/5#issuecomment-7675407966)
and [unchanged posterior](https://github.com/jibanCat/gp_dla_finder/pull/5#issuecomment-7674087777).
No tuning on D3 results. No survey or catalogue inference.

## Data and independent pilot construction

Use the original continuous PW14 per-dex prior on 17.2 to 22.5, ordered
windows, minimum separation, line-only joint transmission, normalization,
noise and accelerated GP score. Check the original little-endian float64
flux SHA-256 `b8fc3f9aa8d99fb6c665eaa00e8c6a1b7e8edbc00b90f4bf2c0be3c0821b2158`.
In both pilots run four red-to-blue Method B chains, 2,000 warmup and
4,000 retained sweeps each, with the 95% local and 5% full-window rule
per absorber. Only warmup adapts scales. Include repeats after rejection.

* P0 reproduces the archived pilot from scratch (seed vector
  2026121355, 2, 1, 20, 0). Require the original retained-draw SHA-256
  `61a2678da53457e0e4badf88fe353f67f2bd2254468cc41a52c3bcc8ac28e792`.
* P1 starts afresh, without the P0 draws, pilot point, scales or fitted
  peak locations. For each chain j from 0 through 3, scramble 2,048 Sobol
  points over the full cube with NumPy default generator seed vector
  (20261216, 50, j, 0). Start at the best feasible score in quarter j of
  the **allowed red component redshift window**, ordered blue to red.
  Seed the chain with (20261216, 50, j, 1). The quarters constrain only
  initialization. All four coordinates remain free thereafter.
  The pilots share data, target, split, sampler family and proposal family.

For each pilot separately, split all 16,000 joint draws at red-component
redshift 3.25 (lower side includes equality). Apply the approved unit-cube
moments, population covariance convention, scale inflation and diagonal
floor separately to the two groups. Freeze both proposals before any
integration. Do not move the split, refit on the weighted samples, or
borrow from the other pilot. A side is a region and may have substructure.

## Twelve first attempts

For each pilot use three independent batches of 8,192 and three **fresh**
batches of 32,768. NumPy default generator seed vectors (20261216, 51,
pilot index, batch size, repeat index), indices zero-based. No nesting.
Draw a component independently for every point. Allocate 45% probability
to each untruncated four-dimensional Student t with five degrees of
freedom and 10% to the full cube. Evaluate the normalized **entire**
mixture at every point. Keep out-of-support proposals with zero weight.
Never resample or clip. Compute in log space.

Record both probabilities, global and within-side importance ESS, largest
single and top-ten normalized weight shares globally and within each side,
and the 16th, 50th and 84th weighted marginal percentiles of both redshifts
and both log columns for every batch. Use the existing inverse empirical
CDF convention (first crossing). Side diagnostics use the realized
redshift region, irrespective of generating component, with its weights
renormalized locally. ESS uses the existing reciprocal sum of squared
normalized importance weights. Count proposals, score calls and invalid
draws. Time initialization, pilot and integration separately, one worker
and one numerical thread. Keep the raw arrays and failed attempts.

## Decision rules fixed before sampling

These are engineering tolerances for a **stability screen**, with no
claim to a specified confidence level or a rigorous error bound.

| Per batch, inclusive | 8,192 | 32,768 |
|---|---:|---:|
| Minimum global ESS | 400 | 1,600 |
| Minimum ESS on **each** side | 100 | 400 |
| Maximum global weight, single / top ten | 1% / 5% | 1% / 5% |
| Maximum on each side, single / top ten | 2% / 10% | 2% / 10% |

The ESS floors scale with budget to require growth in useful sample
size. The separate concentration limits guard against a few influential
points even if total ESS seems adequate. Compare **unrounded** values.

* Across **all 12** batches require a lower-side probability range of at
  most 5 percentage points. Across the **six large** batches require at
  most 3 points. Both include within- and between-pilot changes.
* Across all 12 require the range of each of the 12 marginal quantiles
  to be at most 10% of the narrowest batch central 68% width of its own
  coordinate. This extends the existing individual-interval tolerance.
  No averaging away outliers, no pooled estimate used to pass a check.
* Numerical controls must agree to absolute error 1e-7 in supported
  log-posterior score against the package path at the leading weight
  on either side and the first eight feasible draws per batch. Require
  full-mixture log density agreement within 1e-8 against an independent
  normalized implementation on all draws.
* A missing pilot group or batch, failed start, missing positive side
  weight, unexpected nonfinite computation (out-of-support log weights must be
  negative infinity), zero total weight, nonpositive width,
  failed identity or failed numerical control makes the experiment
  **inconclusive**. Retain the reason and report the remaining valid
  diagnostics. A complete valid experiment missing any statistical limit
  **fails**. Only one meeting every limit **passes the stability screen**.
  Do not replace unsuccessful runs or spend additional sampling budget.

Even a pass cannot establish accuracy. Both proposals could miss the same
region. Report the extremes and compare against the previously published
chain traces and importance estimates without treating either as truth.
No production changes, larger MCMC run, or merger decision follows.
