# Launch kit for the GP DLA Finder on NERSC (review copy)

This directory is an export of the launch kit that produced the qualification results posted on
[PR #4](https://github.com/jibanCat/gp_dla_finder/pull/4) and
[PR #9](https://github.com/jibanCat/gp_dla_finder/pull/9). It is here so that those results can be
checked against the code that made them. It is a draft for review, not an installable package, and
it changes nothing in the Finder.

The kit itself lives in a local repository on the cluster. `EXPORTED_FROM.txt` names the kit commit
this copy was made from, and the PR comments under `reports/` name the jobs they report.

## What is here

| Path | Purpose |
|---|---|
| `kit/desi_reader.py`, `kit/desi_reader_oracle.py`, `kit/verify_reader.py` | Read DESI coadds or mock spectra into the arrays the legacy pipeline hands to inference, and verify them bitwise against that pipeline |
| `kit/run_mock.py` | Node runner: mock files through `Finder.run` in a pool of workers, with receipts and resume |
| `kit/compare_mock_runs.py` | Two runs of the same sightlines at the Finder's frozen tolerances |
| `kit/replay_mock.py` | Controlled replay: the CPU production's stored resampling draws through the unchanged Finder |
| `kit/mock_seed_stability.py` | Spread of the multi-absorber rungs between runs that differ in the random stream |
| `kit/score_mock.py` | Truth scoring with the legacy scorer's matcher and cuts, plus jackknife errors, multiplicity and recovery tables |
| `kit/stage_profile.py`, `kit/analyze_a100.py` | Single-worker stage timing and the A100 benchmark analysis |
| `kit/grids/convert_deployed_grid.py` | Lossless conversion of the deployed sampling grid to the Finder's format |
| `bin/submit.sh`, `bin/budget.py` | The only path to `sbatch`: pinned checkout, budget pools, append-only ledger |
| `bin/archive_run.py`, `kit/verify_artifacts.py` | Copy a run to permanent storage and verify every checksum |
| `slurm/*.sbatch` | The jobs behind each posted result |
| `docs/MOCK_QUALIFICATION_PLAN.md` | The staged mock qualification plan |
| `reports/` | The PR comments as posted |

## What is not here, and why

- `pins.env`. Every entry point sources it. It holds the cluster paths, accounts and input-file
  checksums of one collaboration. `pins.env.example` keeps the variable names and comments, with
  internal values replaced by `<set locally>`.
- Mock and survey data, the trained model's source file, and documents that quote internal
  production records.

## Running it elsewhere

The scripts expect the frozen Finder checkout named by `FINDER_SHA`, the runtime in `RUNTIME_MODULE`
and, for the readers and the scorer, a DESI software stack and the legacy pipeline's source tree
(`MOCK_MIRROR`). Without those inputs the code can be read and the logic checked, but the mock jobs
cannot be rerun. The Finder-side commands in each PR comment need only the Finder checkout.
