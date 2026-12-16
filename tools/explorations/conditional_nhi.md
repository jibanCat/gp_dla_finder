# After a detection, how much support can a refit discard?

This experiment asks for the redshift and log₁₀ N_HI of each absorber **conditional on a fixed count and component assignment**. A narrow refit works reasonably well for the isolated absorber here. For the weaker member of a blend, it can give a precise-looking interval around the wrong column. The historical DESI catalogue's local M1 RMS and the model count probabilities serve different purposes from these conditional intervals.

## Run it

From this PR checkout, install the package with `python -m pip install -e .`. The script uses the bundled trained GP and generates its spectra locally. Run these commands with one BLAS thread for repeatable performance. The second command increases both the pilot and refit budgets eightfold on identical flux draws.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python tools/explorations/conditional_nhi.py
python tools/explorations/conditional_nhi.py --power 13
```

To isolate numerical variation, compare two independent proposal scrambles on the same first mock at the larger budget.

```sh
python tools/explorations/conditional_nhi.py --power 13 --trials 1
python tools/explorations/conditional_nhi.py --power 13 --trials 1 --sampling-seed 617
```

## What is being fitted?

- Each case has eight independent draws of the rank-30 GP continuum, forest scatter and measurement noise at its fixed truth. Fits marginalize the GP with the same low-rank Gaussian likelihood used by the Finder. The 150 pixels span 1055–1092 Å in the quasar rest frame. They cover the absorber Lyα features. Detector noise has standard deviation 0.2 in normalized flux. Normalization and mean-flux hyperparameters are held fixed. The instrument uses the DESI kernel with joint multi-absorber convolution and line opacity only. [Script](conditional_nhi.py) · [GP likelihood](../../src/gp_dla_finder/gp/likelihood.py) · [Profile](../../src/gp_dla_finder/voigt.py)
- M1 has a true component at (3.2247, 20.53), with redshift support [3.20, 3.25]. M2 has components at (3.2261, 20.83) and (3.2427, 20.17). All four M2 parameters vary. The bluer and redder components are assigned the disjoint windows [3.20, 3.235) and [3.235, 3.270), respectively. This deliberately supplies the association. The historical minimum redshift difference of approximately 0.01 applies.
- The experimental prior is uniform in each stated redshift window and in log₁₀ N_HI from 19.5 to 21.7, restricted to allowed pairs. This benchmark conditions on the injected count without invoking the Finder's selector. It therefore excludes count-selection error, alternative associations, and systems whose two components occupy the same window. Production refitting would need an explicit choice of prior, commonly the same parameter prior as the selected model.

## Three ways to spend the samples

The **broad** method samples the stated prior bounds using scrambled Sobol points. The **local** method first locates the best sampled likelihood in a broad pilot. It recentres a box with half-widths of 10% of the original redshift range and 12% of the log-column range on each component, clips that box to the bounds, and samples only inside it. Its estimand is conditional on this data-dependent box.

The **mixture** uses half its points in that box and half across the broad bounds. In unit prior coordinates its proposal density is `q(u) = 0.5 + 0.5 * inside_box(u) / box_volume`. The fit weights each allowed sample by `L(u) / q(u)`, then normalizes the weights to obtain marginal quantiles. Broad and local samples have constant proposal densities on their respective supports. The separate pilot sets the box and contributes no samples to the reported posterior. The search over counts and its historical estimator play no role in this importance correction. [Veach & Guibas (1995), multiple importance sampling](https://www-graphics.stanford.edu/papers/combine/)

Each reported method uses 1,024 refit proposals by default. The two targeted methods also need 256 pilot proposals. Broad sampling can skip that cost. The script reuses the first half of each refit block for the mixture so all three comparisons use matched flux and no extra likelihood evaluations for the mixture.

## Results on matched spectra

Numbers below are medians across eight noise/GP realizations, from NumPy 2.2.6 and SciPy 1.18.1 with seed 6486. Error is the absolute difference between the posterior median and the injected log column. Width is the marginal 84th minus 16th percentile. Hits count intervals containing the fixed true column. The script prints the corresponding redshift metrics for every component.

| Component | Sampling | Median absolute error (dex) | Median width (dex) | Hits / 8 |
|---|---|---:|---:|---:|
| M1, isolated | Broad | 0.065 | 0.153 | 5 |
| | Local | 0.076 | 0.134 | 5 |
| | Mixture | 0.074 | 0.131 | 5 |
| M2, stronger | Broad | 0.176 | 0.446 | 5 |
| | Local | 0.279 | 0.230 | 3 |
| | Mixture | 0.236 | 0.373 | 5 |
| M2, weaker | Broad | 0.154 | 0.620 | 6 |
| | Local | 0.311 | 0.249 | 0 |
| | Mixture | 0.287 | 0.600 | 6 |

For the weaker member, the median redshift interval width was 0.00309 locally versus 0.00583 for the mixture. They contained the injected redshift on 2/8 and 6/8 spectra. The mixture estimated median posterior mass outside the pilot box of 0.4% for M1 and 80.3% for M2. The M2 mixture also concentrated its weights heavily, with median effective sample size `1 / sum(w²)` of 6.2. These mass estimates are numerical diagnostics.

At **8,192 refit points** plus 2,048 pilot points for the targeted methods, the weak M2 component's local width was 0.299 dex (3/8 hits), broad width 0.875 dex (8/8), and mixture width 0.906 dex (8/8). Median M2 mixture effective sample size rose to 19.8. Re-scrambling the first M2 spectrum at this higher budget changed its weak-component mixture width from 0.656 to 0.513 dex. A large proposal count alone does not establish stable endpoints. The eight fixed-truth replications describe these fixtures only. Assessing 68% coverage among detections requires a population of injections passed through selection, plus uncertainty on that coverage.

## Choices for the next experiment

1. **Target.** Prefer a joint refit over all component redshifts and columns, with the fit conditioned on a recorded selected count. Decide whether the catalogue also needs alternative associations or probabilities across counts. Narrow catalogue windows would impose an additional condition that should travel with any interval.
2. **Allocation.** Compare broad-only and a multiple-region proposal that retains broad support on full sightlines. Isolated M1 showed little gain here, while M2 needs a larger effective sample. Use independent scrambles and track quantile movement and effective sample size before adopting a precision target.
3. **Validation.** Compare with high-budget reference fits, then measure conditional interval coverage after selection across S/N, separation and column contrast. Include incorrect selected counts, masked pixels, and continuum mismatch. The study does not establish a replacement for the historical RMS fields.
