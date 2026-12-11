# FILTER screening and adaptive model comparison

FILTER provides a quick single-absorber screen and an adaptive multi-absorber
search. The measurements below compare the single-absorber screen against the
full grid. The DESI multi-absorber comparison has its own controls and stopping
rules.

:::{important}
**FILTER is opt-in.** This package’s DESI presets use the full configured
QMC grid. Request FILTER explicitly with `filter_low_likelihood=True`.
`Result.evidence_mode`, extended FITS and structured JSON identify the mode.

```python
Config.desi_y3(max_absorbers=1)  # full grid (default)
Config.desi_y3(max_absorbers=1, filter_low_likelihood=True)  # opt-in screening
```
:::

## A note on the word "exact"

The output label `evidence_mode="exact"` is there for API compatibility. It means
*use the whole configured QMC grid instead of a prefix*. It does not mean an
analytic integral, zero numerical error, or proven convergence.

For v0.1, we use the **100,000-sample full-grid result** as a practical
reference. It is already slow on a laptop, and the result still changes between
10,000 and 100,000 samples, so this should not be read as proof of convergence.

## Single-absorber screening

With `max_absorbers=1`, FILTER evaluates the M1 evidence on a fixed grid prefix.
With the Lyman continuum disabled, its evidence matched the reference `FILTER=1`
result bitwise on the tested spectra. For a grid of size `N`, the prefix has
`min(N, max(N // 20, filter_n_initial_floor))` points. The default floor is
5,000. The screening score is the prefix M1 log evidence minus the M0 log
evidence.

This has two practical consequences:

* **The saving is not 20× everywhere.** The 5000-sample floor gives ~2× at
  the 10,000-sample operating point, ~10× at 50,000, and reaches ~20× only at
  100,000;
* **The prefix estimate is deterministic.** Repeating the run on the same
  spectrum and grid evaluates the same set of points.


![Configured sample budget against the number of samples FILTER evaluates, showing a fixed 5,000-sample prefix at every budget](_static/figures/filter-prefix-universal.svg)

*At the 10,000- and 100,000-sample operating points, `coarse_scan_size` selects the same 5,000-point prefix. Increasing the grid budget makes the full-grid comparison more expensive.*

## M1 estimates with identical 5,000-point prefixes

At both the 10,000- and 100,000-sample operating points, FILTER evaluated
**exactly 5000 samples** and returned the same answer: identical posteriors to
within 3.9 × 10⁻¹⁵ and log-evidences to within 2.3 × 10⁻¹³ nat across the corpus,
which is floating-point round-off.

The full-grid estimator continues to change. Its posterior for the marginal
case increases from 0.5008 at 10,000 samples to 0.5176 at 100,000 samples.

:::{important}
In this comparison the larger grid changes only the full-grid result. Changing
the prefix changes the samples entering M1. An adaptive M2–M4 search can also
change when the grid outside an identical prefix changes.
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
selection in this comparison uses the null and one-absorber models and reports
at most one candidate per spectrum. Both the experimental full-grid search
and the adaptive multi-absorber FILTER search can fit up to four.

:::{warning}
For scientific analyses sensitive to the M1 evidence, including selection near
a decision threshold, compare the prefix result against a full-grid run.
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
    multi_absorber_convolution="legacy",
    include_lyman_limit=False,
)
result = Finder(config).run(spectrum, targetid=targetid)
print(result.ladder.log_evidences, result.ladder.selected_model)
catalogue = results_to_catalogue([result], detection_threshold=0.0)
```

The upstream LOA V1 launcher searches one H I family with up to four
absorbers. It enables empirical-Bayes mean-flux fitting and baseline stopping.
The comparison selects historical instrumental broadening and disables continuum
opacity. General multi-absorber science fits use `auto` to broaden the product
of transmissions once. In the example, a threshold of zero exports the winning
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

`GPDLF_SCREENING_SCORE` in extended FITS, and `screening_score` in structured
JSON, preserve the prefix log Bayes factor of M1 against M0. This ranking
statistic can differ from the final log Bayes factor after refinement. A direct
full-grid fit has no screening history and leaves the score unavailable.

## Reproducing it

```bash
python tools/compare_filter.py --samples 10000 --json filter_10k.json
python tools/compare_filter.py --samples 100000 --json filter_100k.json
```

The 100,000-sample run takes roughly ten minutes on a laptop.
