# FILTER: fast screening, not full-grid evidence

FILTER is useful for a quick first pass through many spectra. It does not give
the same calculation as the full grid, so you should treat it as a screening
method. This page shows what it computes and how large the differences were in
our constructed test set.

:::{important}
**FILTER is opt-in.** This package’s DESI presets use the full configured
QMC grid. You have to request FILTER explicitly, and its output remains labeled
`filter` in the `Result`, each catalog row, and the run record.

```python
Config.desi_y3(max_absorbers=1)  # full grid (default)
Config.desi_y3(max_absorbers=1, filter_low_likelihood=True)  # opt-in screening
```
:::

## A note on the word "exact"

The name `mode="exact"` is there for API compatibility. In practice, it means
*use the whole configured QMC grid instead of a prefix*. It does not mean an
analytic integral, zero numerical error, or proven convergence.

For v0.1, we use the **100,000-sample full-grid result** as a practical
reference. It is already slow on a laptop, and the result still changes between
10,000 and 100,000 samples, so this should not be read as proof of convergence.

## What FILTER computes

For the **one-absorber** evidence, FILTER is not an adaptive approximation. We
verified it bitwise against the reference implementation's `FILTER=1` path. The
region-of-interest refinement does not contribute at $k = 1$; the calculation
uses the same quasi-Monte-Carlo estimator restricted to the first
`max(num_samples // 20, 5000)` grid points.

This has two practical consequences:

* **The saving is not 20× everywhere.** The 5000-sample floor gives ~2× at
  the 10,000-sample operating point, ~10× at 50,000, and reaches ~20× only at
  100,000;
* **The error is deterministic.** A prefix of a low-discrepancy sequence remains
  low-discrepancy. Its error is much smaller than the error from a random
  subsample, but it does not average away.


![Configured sample budget against the number of samples FILTER evaluates, showing a fixed 5,000-sample prefix at every budget](_static/figures/filter-prefix-universal.svg)

*The 5,000-sample floor in `max(num_samples // 20, 5000)`, computed with `coarse_scan_size`. At the 10,000- and 100,000-sample operating points, FILTER evaluates the same prefix. The speedup grows while the estimate remains unchanged.*

## Raising `num_samples` does not improve a FILTER result

At both the 10,000- and 100,000-sample operating points, FILTER evaluated
**exactly 5000 samples** and returned the same answer: identical posteriors to
within 3.9 × 10⁻¹⁵ and log-evidences to within 2.3 × 10⁻¹³ nat across the corpus,
which is floating-point round-off.

The full-grid estimator continues to change. Its posterior for the marginal
case increases from 0.5008 at 10,000 samples to 0.5176 at 100,000 samples.

:::{important}
The gap between the two therefore **grows** with `num_samples`. A larger grid
changes only the full-grid result. FILTER appears faster by comparison, but the
screening calculation itself has not improved.
:::

## Runtime and measured differences

Measured over a fifteen-case generated corpus (`tools/compare_filter.py`), with
classification taken at thresholds of 0.5, 0.9 and 0.98, **against the adopted
100k full-grid reference**:

| operating point | classification differences | worst \|Δ p_absorber\| | worst \|Δ log Z\| | speedup |
|---|---|---|---|---|
| 10,000 samples | **1 / 15** | 8.3 × 10⁻³ | 32.7 nat | ~2× |
| 100,000 samples | **3 / 15** | 2.0 × 10⁻² | 178.3 nat | ~20× |

**Classification can differ.** An earlier eight-case corpus showed no
differences because every posterior was saturated at 1.000000. In the present
corpus, cases constructed to lie near a threshold can fall on opposite sides:

| case | 100k full-grid | filter | threshold |
|---|---|---|---|
| `marginal-p050` | 0.51764 | 0.49780 | 0.5 |
| `marginal-p090` | 0.90072 | 0.89123 | 0.9 |
| `marginal-p098` | 0.97932 | 0.98275 | 0.98 |

All three appear at 100,000 samples; at 10,000 only `marginal-p050` does. Both
directions occur. For `marginal-p098`, FILTER crosses the threshold while the
100,000-sample full-grid reference does not.

:::{warning}
**The reference also moves.** `marginal-p090` and `marginal-p098` change sides
between the 10,000- and 100,000-sample full-grid results. So we should not say
that FILTER is wrong and the full grid is physically right. The 100,000-sample
result is simply the practical reference we use for v0.1.
:::

**Reported evidences move much more than posteriors.** The high-column DLA moves
by 178 nat while its posterior remains saturated at 1.0. This difference matters
for log Bayes factors, model-comparison statistics, and downstream analyses that
use `log Z`.

**Multiple absorbers were not a special failure mode in this small corpus.** The
three cases, with two separated, two blended, and strong-plus-weak absorbers,
showed no classification differences and changed by at most 21 nat. The model
selection still compares the null model with a one-absorber model. These results
do not validate multi-absorber inference; {doc}`tutorial` explains that the
package reports at most one candidate.

:::{warning}
If you need model comparison, a column-density distribution fit, an
evidence-weighted stack, or a posterior near a decision threshold, rerun the
full-grid path. FILTER is mainly for the rough first look.
:::

:::{note}
This corpus is fifteen *generated* spectra. The marginal cases were constructed by
bisecting on column density until the full-grid posterior landed on a threshold,
so **3/15 reflects how the corpus was built and is not a survey error rate**. The
useful conclusion is that decision differences do occur and can go in either
direction. FILTER remains supported, opt-in, and provisional.
:::

## DESI FILTER with two through four absorbers

```python
from gp_dla_finder import Config
from gp_dla_finder.finder import Finder, results_to_catalogue

config = Config.desi_y3(
    max_absorbers=4,
    experimental_multi_absorber=True,
    filter_low_likelihood=True,
)
result = Finder(config).run(spectrum, targetid=targetid)
print(result.ladder.log_evidences, result.ladder.selected_model)
catalogue = results_to_catalogue([result], detection_threshold=0.0)
```

The LOA V1 preset used by the upstream launcher searches a single H I model
family with up to four absorbers. It enables empirical-Bayes mean-flux fitting
and baseline stopping. In the example, a threshold of zero exports the winning
model's components, as the DESI writer does. A winning null produces zero
absorber rows. A positive threshold applies an additional catalogue selection.
[Upstream LOA configuration](https://github.com/jibanCat/desi_gpy_dla_detection/blob/d5b306e6e2c8d89cdb38a6201b690557f2798f28/slurm/nersc/production/loa_nersc_v1.env#L32-L48)

The first 5,000 of the 50,000 grid points determine the M1 evidence and its
screening score. A prefix sample whose shifted log likelihood exceeds the
prior-adjusted null opens a redshift neighbourhood of ±0.02. Additional M1
samples in those neighbourhoods contribute to resampling and candidate
selection. M2–M4 evaluate retained proposals outside the prefix. Their evidence
combines the retained and rejected regions according to their prior mass.
With baseline stopping, a model below the adjusted null or a decline from the
previous absorber model ends the search after the current model. Remaining
rungs have missing evidence and `evaluated=False` in structured results.
[Upstream FILTER estimator and stopping rules](https://github.com/jibanCat/desi_gpy_dla_detection/blob/d5b306e6e2c8d89cdb38a6201b690557f2798f28/gpy_dla_detection/dla_gp.py#L708-L1082)

An empty retained region normally ends the ladder after M1. Enabling
`filter_empty_mask_fallthrough` uses the full grid for the M1 integral in this
case. `screening_n_evaluated` and `screening_score` still describe the prefix,
and `n_evaluated` describes the M1 evidence integral.

### Catalogue error columns

DESI-compatible, lines-only multi-absorber FILTER with reference arithmetic,
legacy broadening and the DESI kernel reproduces the upstream local RMS.
For each selected component, the calculation uses the M1 likelihood samples
within `|Δz| < 0.1` and `|Δlog₁₀ NHI| < 0.5 dex`. It takes the square root of
the likelihood-weighted mean squared distance from the selected component in
each coordinate. For an M4 result, each of the four widths still uses the M1
sample distribution. The widths can be dominated by a single grid point.
The result provenance contains `parameter_error_method=desi_m1_local_rms`.
[Upstream estimator](https://github.com/jibanCat/desi_gpy_dla_detection/blob/d5b306e6e2c8d89cdb38a6201b690557f2798f28/gpy_dla_detection/compute_1sigma_errors.py#L113-L191)

## The screening score

In FILTER mode, each absorber row carries `GPDLF_SCREENING_SCORE`, the prefix log
Bayes factor for absorber over null. Use it as a **ranking statistic**, not a
probability or full-grid evidence. In full-grid mode it is `NaN`, which just
means that no screening step was run.

## Reproducing it

```bash
python tools/compare_filter.py --samples 10000 --json filter_10k.json
python tools/compare_filter.py --samples 100000 --json filter_100k.json
```

The 100,000-sample run takes roughly ten minutes on a laptop.
