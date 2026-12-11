# Catalog output

Choose strict FITS for existing DESI readers, extended FITS to track every
attempted sightline, and JSON to inspect model selection. The
{doc}`tutorial` shows how to write the extended catalogue and JSON together.

## Strict legacy

`gp_dla_finder.io.fits.write_legacy_catalogue` writes the historical DESI DLA
catalog columns in their original order. The `DLACAT` binary table contains one
row per absorber:

```
TARGETID  RA  DEC  Z_QSO  SNR_FOREST  SNR_REDSIDE
DLAID  Z_DLA  Z_DLA_ERR  NHI  NHI_ERR  DLAFLAG
P_DLA  P_NULL  LOGP_DLA  LOGP_NULL  MODEL_P
```

A two-absorber detection has two rows with the same `TARGETID`. Read
`P_DLA` once per spectrum. Read `MODEL_P` by row, with the first row
reporting M1 and the second reporting M2. The search limit in
`GPDLF_MAX_DLAS` can be larger than the number of rows.

See {mod}`gp_dla_finder.catalogue` for the probability columns and
{func}`~gp_dla_finder.io.fits.write_legacy_catalogue` for the missing-width
convention. The {doc}`filter` guide explains the historical RMS flag.

:::{danger}
**This product cannot represent a spectrum with no absorber.** A null result, a
quality rejection, an inference failure, and an unprocessed spectrum are all
absent from the table. The strict product lists absorbers but cannot define a
processed parent sample for population analysis. If you need that, use the
extended product.
:::

## Extended

`write_catalogue` adds three extensions after the primary HDU.

| HDU | contents |
|---|---|
| `DLACAT` | the legacy columns, in order, **plus** new namespaced fields |
| `SPECTRA` | one row per *attempted* spectrum, with status and reason code |
| `RUNINFO` | a header with run-level configuration and provenance |

Old readers can keep using the historical columns, while newer code can use
namespaced fields such as `GPDLF_LOG_EVIDENCE_ABSORBER`,
`GPDLF_LOG_BAYES_FACTOR`, `GPDLF_EVIDENCE_MODE`, and
`GPDLF_SCREENING_SCORE`.

### Status

`SPECTRA.GPDLF_STATUS` is one of:

`completed`
: inference ran. `GPDLF_N_ABSORBERS` may be zero.

`insufficient_data`
: the spectrum is valid but cannot support inference because it is fully masked,
  lacks normalization coverage, or contains too few usable pixels.

`quality_rejected`
: a named quality policy rejected the spectrum. The measured usable fraction is
  recorded with the decision.

`failed`
: the numerics failed on otherwise valid input.

### Combining results

Use {func}`~gp_dla_finder.finder.results_to_catalogue` to select detections.
When combining results, use the same numerical GP model, sample grid and
absorber prior for every spectrum. External inputs can share a name and
still differ in content. Extended FITS `RUNINFO` and JSON record the final
inputs as `GPDLF_ASSET_DIGEST` when known. For older scalar imports, see
{meth}`~gp_dla_finder.finder.Result.refined`.

Keep the JSON run record or save the threshold separately for FITS analyses.
Use separate files for different configurations and check the evidence mode
on each completed spectrum, especially if the first spectrum was rejected.

## The structured JSON result

Inspect the file written by the tutorial. For a multi-absorber run the
loop prints one entry for each configured model.

```python
from gp_dla_finder.io.structured import read_structured_results

payload = read_structured_results("run.json")

for spectrum in payload["spectra"]:
    for model in spectrum["models"]:
        print(model["model_label"], model["posterior"], model["evaluated"])
```

Check `evaluated` alongside each posterior. Zero weight can indicate
missing evidence or negligible support. See
{mod}`gp_dla_finder.io.structured` for examples and JSON missing values.
Neither format stores the individual QMC draws.

## Reading one back

```python
from gp_dla_finder.io.fits import read_catalogue_metadata

run = read_catalogue_metadata("absorbers.fits")  # extended tutorial output
run["GPDLF_SCHEMA_VERSION"]
```

The reader rejects an unsupported schema **major** version.
