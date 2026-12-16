#!/bin/bash
# Stage M1 on a CPU node: the scalar reference of the A100 mock run, and the controlled replay of
# the CPU production's stored resampling (kit/replay_mock.py). Exclusive node, 128 workers.
#SBATCH --job-name=gpdla-mock-cpu
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --exclusive
#
#   bin/submit.sh --kind mock-cpu --script slurm/mock_m1_cpu.sbatch --time H:MM:SS [--submit] -- \
#       KEY:A:B [KEY:A:B ...]
# For every mock and position range, in order of value:
#   scalar   kit/run_mock.py --backend scalar, seed 0: the same sightlines, code and stream as the
#            A100 run, so kit/compare_mock_runs.py can gate every rung at the frozen tolerances;
#   replay   kit/replay_mock.py per position, scalar backend: every sightline whose CPU-production
#            run went past one absorber, scored again on that run's own stored draws.
# Output goes to $KIT_CPU_OUT_ROOT/<jobid> (CFS; nothing here needs Lustre).

set -uo pipefail
t0=$(date +%s)
limit=$(squeue -h -j "$SLURM_JOB_ID" -o %l | awk -F: '{ if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
deadline=$(( t0 + limit - 90 ))
: "${KIT_ROOT:?submit through bin/submit.sh}"
: "${KIT_CPU_OUT_ROOT:?}"
[ $# -ge 1 ] || { echo "usage: KEY:A:B [KEY:A:B ...]" >&2; exit 2; }
FINDER="${SLURM_SUBMIT_DIR:?}"
OUT="$KIT_CPU_OUT_ROOT/$SLURM_JOB_ID"
mkdir -p "$OUT"
KIT_RUNTIME_DIR="$OUT/runtime" bash "$KIT_ROOT/bin/runtime_probe.sh"
( cd "$FINDER" && git rev-parse HEAD && git status --short ) > "$OUT/finder-revision.txt" 2>&1
( cd "$KIT_ROOT" && git rev-parse HEAD && git status --short ) > "$OUT/kit-revision.txt" 2>&1
export PYTHONPATH="$FINDER/src:$FINDER${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
runs="$OUT/runs.tsv"
printf 'name\texit\tseconds\tstart_utc\n' > "$runs"
status=0

run() {  # name, then the python arguments
    local name=$1; shift
    local left=$(( deadline - $(date +%s) ))
    if [ "$left" -lt 60 ]; then
        printf '%s\tskipped\t\t\n' "$name" >> "$runs"; status=1; return
    fi
    local start s rc
    start=$(date -u +%FT%TZ); s=$(date +%s)
    timeout "$left" srun --ntasks=1 --cpus-per-task=256 --cpu-bind=cores python -B "$@" > "$OUT/$name.log" 2>&1
    rc=$?
    printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - s ))" "$start" >> "$runs"
    echo "mock-cpu: $name exit=$rc after $(( $(date +%s) - t0 )) s"
    [ "$rc" -eq 0 ] || status=1
}

for spec in "$@"; do
    IFS=: read -r key first last <<< "$spec"
    run "scalar-$key" "$KIT_ROOT/kit/run_mock.py" --mock "$key" --positions "$first:$last" \
        --out "$OUT/$key/scalar" --backend scalar --workers 128 --seed 0
done
for spec in "$@"; do
    IFS=: read -r key first last <<< "$spec"
    for (( position = first; position < last; position++ )); do
        run "replay-$key-$position" "$KIT_ROOT/kit/replay_mock.py" --mock "$key" --position "$position" \
            --out "$OUT/$key/replay-$position" --backend scalar --workers 128
    done
done
printf 'status=%s\nelapsed_s=%s\nend=%s\n' "$status" "$(( $(date +%s) - t0 ))" "$(date -u +%FT%TZ)" > "$OUT/exit.txt"
chmod -R g+rX,o-rwx "$OUT" 2>/dev/null
exit "$status"
