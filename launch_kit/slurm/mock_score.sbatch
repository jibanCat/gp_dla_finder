#!/bin/bash
# Score an archived mock run: against the CPU production (kit/compare_mock_runs.py,
# kit/mock_seed_stability.py) and against truth (kit/score_mock.py, which runs the legacy scorer
# unchanged). Light, single-core work, so a few cores of a shared CPU node.
#SBATCH --job-name=gpdla-mock-score
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#
#   bin/submit.sh --kind mock-cpu --script slurm/mock_score.sbatch --time H:MM:SS --cpus 8 [--submit] -- \
#       KEY RUN_DIR [REFERENCE_CATALOGUES]
# RUN_DIR is a kit/run_mock.py output on CFS. The reference is the CPU production pinned as
# MOCK_<KEY>_CPU_PROCESSED; REFERENCE_CATALOGUES is where its slice catalogues are when that is not
# the same directory. Output: $KIT_CPU_OUT_ROOT/<jobid>/ (compare.json, stability.json, score/).
# MOCK_STABILITY_RUNS, when set, lists more run directories of the same sightlines (other seeds,
# separated by spaces); they join the stability report and nothing else.
# The job's exit status is that of the deterministic-rung comparison and of the scoring.

set -uo pipefail
: "${KIT_ROOT:?submit through bin/submit.sh}"
: "${KIT_CPU_OUT_ROOT:?}"
[ $# -ge 2 ] || { echo "usage: KEY RUN_DIR [REFERENCE_CATALOGUES]" >&2; exit 2; }
key=$1; run=$2
# shellcheck source=/dev/null
source "$KIT_ROOT/pins.env"
reference_name="MOCK_${key}_CPU_PROCESSED"; reference=${!reference_name:?no pinned CPU production for $key}
catalogues=${3:-$reference}
OUT="$KIT_CPU_OUT_ROOT/$SLURM_JOB_ID"
mkdir -p "$OUT"
( cd "$KIT_ROOT" && git rev-parse HEAD && git status --short ) > "$OUT/kit-revision.txt" 2>&1
printf 'key=%s\nrun=%s\nreference=%s\ncatalogues=%s\n' "$key" "$run" "$reference" "$catalogues" > "$OUT/inputs.txt"
export PYTHONDONTWRITEBYTECODE=1

srun python -B "$KIT_ROOT/kit/compare_mock_runs.py" --a "$run" --b "$reference" --b-catalogues "$catalogues" \
    --b-legacy --label "$key against the CPU production" --out "$OUT/compare.json" > "$OUT/compare.log" 2>&1
rc_compare=$?
read -r -a more <<< "${MOCK_STABILITY_RUNS:-}"
srun python -B "$KIT_ROOT/kit/mock_seed_stability.py" --runs "$run" "${more[@]}" "$reference" \
    --catalogues "$run" "${more[@]}" "$catalogues" \
    --out "$OUT/stability.json" > "$OUT/stability.log" 2>&1
rc_stability=$?
# the scorer needs the pinned DESI stack, which is another Python environment: start it from a clean one
srun env -i HOME="$HOME" USER="$USER" PATH=/usr/bin:/bin SHELL=/bin/bash NERSC_HOST="${NERSC_HOST:-perlmutter}" \
    bash -lc 'exec "$@"' _ "$KIT_ROOT/bin/desi_py.sh" "$KIT_ROOT/kit/score_mock.py" --mock "$key" --run "$run" \
    --reference "$reference" --reference-catalogues "$catalogues" --out "$OUT/score" > "$OUT/score.log" 2>&1
rc_score=$?
printf 'rc_compare=%s\nrc_stability=%s\nrc_score=%s\nend=%s\n' "$rc_compare" "$rc_stability" "$rc_score" "$(date -u +%FT%TZ)" > "$OUT/exit.txt"
tail -12 "$OUT/score.log"
chmod -R g+rX,o-rwx "$OUT" 2>/dev/null
[ "$rc_compare" -eq 0 ] && [ "$rc_stability" -eq 0 ] && [ "$rc_score" -eq 0 ]
