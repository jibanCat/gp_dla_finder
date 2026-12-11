# Catalog output

There are two FITS outputs and one JSON output. They serve different purposes,
and a multi-absorber run can produce both FITS and JSON.

**FITS is the flat DESI catalog.** One row per absorber, fixed columns, no
nesting and no variable-length arrays. A spectrum with two selected absorbers
contributes two ordinary rows sharing a `TARGETID`. That is the whole
multi-absorber representation in FITS, and it is deliberate — downstream
analyses already read this schema.

**JSON carries the full inference record.** This includes the ladder from M0
through the configured maximum (up to M4),
its priors, evidences and posteriors, the selected model, the evaluated rungs,
and the membership of each absorber. Those relationships do not fit cleanly in
a flat table, so they stay in the structured output.

## Strict legacy

`gp_dla_finder.io.fits.write_legacy_catalogue` writes the historical DESI DLA
catalog columns in their original order. The `DLACAT` binary table contains one
row per absorber:

```
TARGETID  RA  DEC  Z_QSO  SNR_FOREST  SNR_REDSIDE
DLAID  Z_DLA  Z_DLA_ERR  NHI  NHI_ERR  DLAFLAG
P_DLA  P_NULL  LOGP_DLA  LOGP_NULL  MODEL_P
```

`TARGETID` identifies the parent spectrum and `DLAID` identifies the absorber,
as `f"{targetid}00{n}"` with `n` counting from 0 within the spectrum. For a
multi-absorber search, the five legacy probability columns follow the DESI
writer. Each model posterior is normalized over the finite evaluated
rungs.

| column | scope | meaning |
|---|---|---|
| `P_DLA` | spectrum | P(at least one absorber), summed over the evaluated absorber models with finite log joint |
| `P_NULL` | spectrum | `1 - P_DLA` |
| `LOGP_NULL` | spectrum | unnormalized joint of the null model, `log p(D\|M) + log P(M)` |
| `LOGP_DLA` | **per row** | the same joint, for *this row's* absorber-count model |
| `MODEL_P` | **per row** | posterior of *this row's* absorber-count model |

For example, if the search is limited to M2 and selects two absorbers, row 0
carries `MODEL_P = P(M1)` and row 1 carries `MODEL_P = P(M2)`. Both rows
carry `P_DLA = P(M1) + P(M2)`. M3 and M4 contribute if their rungs produced
finite log joints, even when M2 wins. After early stopping, the probabilities
are conditional on the evaluated models. For the standalone M0/M1 Finder,
`LOGP_NULL` and `LOGP_DLA` are the logs of the normalized model probabilities.

The `GPDLF_MAX_DLAS` header keyword on the `DLACAT` HDU of both FITS products
records the configured search limit.

```
GPDLF_MAX_DLAS = 1    # an ordinary null-versus-one run
GPDLF_MAX_DLAS = 4    # a full-grid search configured for M0 through M4
```

A spectrum can stop before this limit. Its structured record lists the
model evidences and evaluation flags. The number of exported absorber rows
sharing its `TARGETID` gives the catalogue multiplicity.

:::{warning}
DESI reference FILTER writes the upstream local M1 RMS width into
`Z_DLA_ERR` and `NHI_ERR`. The absorber HDU identifies it with
`GPDLFERR=desi_m1_local_rms`; extended RUNINFO and JSON record the same
method in `GPDLF_EXPERIMENTAL`. A width can approach zero when the weight
concentrates on one grid point. Coverage as a 68% interval is uncalibrated.
An unavailable width is NaN in the extended product and −1 in the DESI
strict-legacy view. Other Finder paths leave unestimated widths as NaN.
See {doc}`filter` for the sample selection and provenance.
:::

:::{danger}
**This product cannot represent a spectrum with no absorber.** A null result, a
quality rejection, an inference failure, and an unprocessed spectrum are all
absent from the table. The strict product lists absorbers but cannot define a
processed parent sample for population analysis. If you need that, use the
extended product.
:::

## Extended

`write_catalogue` writes three HDUs:

| HDU | contents |
|---|---|
| `DLACAT` | the legacy columns, in order, **plus** new namespaced fields |
| `SPECTRA` | one row per *attempted* spectrum, with status and reason code |
| `RUNINFO` | run-level configuration and provenance, recorded once |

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

### FILTER mode

`GPDLF_EVIDENCE_MODE=filter` identifies the search algorithm. The null log
evidence comes from the GP likelihood. The M1 evidence ordinarily uses the
screening prefix and can use the full grid under the optional empty-region
fallthrough. The structured M2–M4 ladder uses the adaptive evidence estimates.

`GPDLF_SCREENING_SCORE` is the prefix M1 log Bayes factor against M0. It can
survive a full-grid refinement and can differ from the final log Bayes factor.
A direct full-grid run leaves this score `NaN`. See {doc}`filter`.

### The detection threshold

`GPDLF_DETECTION_THRESHOLD` records the posterior threshold used to select
absorber rows. `results_to_catalogue()` requires this value explicitly.

### One run, one provenance

One catalog has one run record. To combine multiple Results, every input
must agree on the run-defining settings and have the same `asset_digest`,
including rejected spectra and non-detections. The digest covers the numerical
GP model, sample grid and absorber prior for the final inference. Two external
priors can share the name `<external>` while holding different values.

Schema 1.3 records the full SHA-256 in extended FITS `RUNINFO` and structured
JSON as `GPDLF_ASSET_DIGEST`. Finder supplies 64 lowercase hexadecimal
characters. Catalogue assembly rejects malformed nonempty digests.
For lines-only scalar refinement, supply provenance from a completed exact
Finder run with a matching evaluation count. The Finder records the source of
its asset digest at fit time. A scalar import can carry that record forward.
Older lines-only scalar Results lack it. To combine them, use the original full
exact Result or rerun the exact fit if only its older provenance survives.
Single Results with unverified assets can be exported with the field omitted.
Older 1.x files remain readable. Newly written strict DESI FITS files report
`GPDLFVER=1.3` and retain the 17 historical columns.

Evidence mode is the only current exception. A mixed file is labeled `mixed` at
run level, while the per-row `GPDLF_EVIDENCE_MODE` value identifies the mode used
for each spectrum.

## The structured JSON result

```python
from gp_dla_finder.io.structured import (
    read_structured_results,
    write_structured_results,
)

write_structured_results("run.json", catalogue)
payload = read_structured_results("run.json")

for spectrum in payload["spectra"]:
    for model in spectrum["models"]:
        print(model["model_label"], model["posterior"], model["evaluated"])
```

One object per spectrum, carrying its models and its absorbers. It needs no
optional dependency — standard library only — so a user without astropy can
still keep the complete result.

Read a model's `posterior` together with `evaluated`. For a rung the Finder
never reached, `evaluated` is `false`, `log_evidence` is `null`, and the
posterior weight is `0.0` in the normalization over finite rungs. An evaluated
model with negligible support can also have a weight of zero. Non-finite
numeric values, including a separately supplied non-finite posterior, serialize
as JSON `null` and read back as Python `None`.

Write both files when the model ladder matters. If your downstream analysis only
needs a flat DLA list, use the FITS file.

## Compact by design

Catalog output contains no QMC or posterior sample arrays. It is the compact
summary used by the DESI workflow, and an explicit schema allowlist keeps large
arrays from entering it accidentally. If you need retained samples or the full
inference state, use a separate HDF5 product.

## Reading one back

```python
from gp_dla_finder.io.fits import read_catalogue_metadata

run = read_catalogue_metadata("catalogue.fits")
run["GPDLF_SCHEMA_VERSION"]
```

The reader rejects an unsupported schema **major** version.
