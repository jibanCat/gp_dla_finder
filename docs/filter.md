# FILTER screening and adaptive model comparison

Use FILTER to screen many sightlines quickly. For a candidate near your
detection threshold, rerun the full grid before deciding. The API label
`exact` refers to that finite grid. It makes no claim of convergence.

## Single-absorber screening

```python
from gp_dla_finder import Config

full = Config.desi_y3(max_absorbers=1)
screen = full.replace(filter_low_likelihood=True)
```

Rank candidates by {attr}`~gp_dla_finder.finder.Result.screening_score`.
The saving depends on how much of the grid the
{func}`~gp_dla_finder.gp.evidence.coarse_scan_size` prefix covers.

![Configured sample budget against the number of samples FILTER evaluates, showing a fixed 5,000-sample prefix at every budget](_static/figures/filter-prefix-universal.svg)

## Runtime and measured differences

On 15 generated spectra, `tools/compare_filter.py` compares the M1 prefix
with the **full grid at the same budget** in each row. The classification
thresholds are 0.5, 0.9 and 0.98. Both budgets use the same 5,000-point
prefix here. The full-grid result can move as the budget changes.

| operating point | classification differences | worst \|Δ p_absorber\| | worst \|Δ log Z\| | speedup |
|---|---|---|---|---|
| 10,000 samples | **1 / 15** | 8.3 × 10⁻³ | 32.7 nat | ~2× |
| 100,000 samples | **3 / 15** | 2.0 × 10⁻² | 178.3 nat | ~20× |

At 100,000 samples these three cases crossed a threshold.

| case | 100k full-grid | filter | threshold |
|---|---|---|---|
| `marginal-p050` | 0.51764 | 0.49780 | 0.5 |
| `marginal-p090` | 0.90072 | 0.89123 | 0.9 |
| `marginal-p098` | 0.97932 | 0.98275 | 0.98 |

At 10,000 samples only `marginal-p050` crossed a threshold. The marginal
spectra were constructed near decision boundaries, so these counts do
not estimate a survey error rate. Even a posterior near one can hide a
large evidence difference. The high-column DLA changed by 178 nat.

These comparisons cover M0 and M1 only. The adaptive search can use
additional proposals beyond the prefix.

## DESI FILTER with two through four absorbers

For the [historical LOA V1 comparison](https://github.com/jibanCat/desi_gpy_dla_detection/blob/d5b306e6e2c8d89cdb38a6201b690557f2798f28/slurm/nersc/production/loa_nersc_v1.env#L32-L48),
use the configuration from the executable parity test. Import
`Config` from `gp_dla_finder` as above.

```{literalinclude} ../parity/test_desi_filter_catalogue.py
:language: python
:start-at: config = Config.desi_y3(
:end-before: model, grid = load_model()
:dedent: 4
```

Supply your `spectrum`, `targetid` and sky coordinates in degrees. A zero
catalogue threshold exports the winning components as in the DESI writer.

```python
from gp_dla_finder.finder import Finder, results_to_catalogue

result = Finder(config).run(spectrum, targetid=targetid)
if result.completed:
    print(result.ladder.log_evidences, result.ladder.selected_model)
catalogue = results_to_catalogue(
    [result],
    detection_threshold=0.0,
    sky_coordinates={targetid: (ra_deg, dec_deg)},
)
```

For science fits, keep the default joint broadening. See {doc}`lls` for
continuum opacity and {mod}`gp_dla_finder.multi` for the adaptive ladder.
The comparison uses shared inputs. Historical NERSC production reproduction
remains unverified.

### Catalogue error columns

`GPDLFERR=desi_m1_local_rms` identifies local M1 grid widths. A single grid
point can dominate them, even for a multi-absorber fit. Their coverage is
uncalibrated. See {attr}`~gp_dla_finder.config.Config.uses_desi_filter_rms`,
{func}`~gp_dla_finder.multi.desi_local_rms`
and the [upstream estimator](https://github.com/jibanCat/desi_gpy_dla_detection/blob/d5b306e6e2c8d89cdb38a6201b690557f2798f28/gpy_dla_detection/compute_1sigma_errors.py#L113-L191).

## Reproduce the single-absorber benchmark

```bash
python tools/compare_filter.py --samples 10000 --json filter_10k.json
python tools/compare_filter.py --samples 100000 --json filter_100k.json
```

The 100,000-sample run takes roughly ten minutes on a laptop.
