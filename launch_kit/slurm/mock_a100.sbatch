#!/bin/bash
# Mock files through the Finder on one A100 node (kit/run_mock.py), once per resampling seed.
# Resources mirror parity/perlmutter_a100.sbatch; QOS and wall time come from bin/submit.sh.
#SBATCH --job-name=gpdla-mock
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#
#   bin/submit.sh --kind mock --script slurm/mock_a100.sbatch --time H:MM:SS [--submit] -- \
#       SEEDS KEY:A:B[:STEP] [KEY:A:B[:STEP] ...]
# SEEDS is a comma-separated list of resampling seeds (production: 0); KEY:A:B is a pinned mock and
# a half-open range of file positions (every STEP-th when given). Each (mock, seed) is one srun
# step, one after the other (concurrent steps of one job stall on this system), writing
# $OUT/<KEY>/seed-<s>/ in the layout of kit/run_mock.py. Seeds are the outer loop, so a job that
# runs short has complete seeds. Workers per GPU (default 12, the packing benchmark's choice) and
# the Voigt backend can be set with MOCK_WORKERS_PER_GPU and MOCK_VOIGT_BACKEND at submission.
# A run too long for one job continues in the next: set MOCK_RESUME_JOB to the earlier job's id and
# the positions it finished are copied in and skipped.

set -uo pipefail
t0=$(date +%s)
limit=$(squeue -h -j "$SLURM_JOB_ID" -o %l | awk -F: '{ if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
deadline=$(( t0 + limit - 120 ))
: "${KIT_ROOT:?submit through bin/submit.sh}"
: "${SCRATCH:?}"
[ $# -ge 2 ] || { echo "usage: SEEDS KEY:A:B [KEY:A:B ...]" >&2; exit 2; }
seeds=${1//,/ }; shift
FINDER="${SLURM_SUBMIT_DIR:?}"
OUT="$SCRATCH/gp-dla-a100/$SLURM_JOB_ID"
mkdir -p "$OUT"
scontrol show job "$SLURM_JOB_ID" > "$OUT.slurm.txt"
( cd "$FINDER" && git rev-parse HEAD && git status --short ) > "$OUT.revision.txt" 2>&1
bash "$KIT_ROOT/bin/runtime_probe.sh"
export PYTHONPATH="$FINDER/src:$FINDER${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
if [ -n "${MOCK_RESUME_JOB:-}" ]; then  # receipts make the copied positions count as done
    cp -a "$SCRATCH/gp-dla-a100/$MOCK_RESUME_JOB/." "$OUT/" || exit 1
    mkdir -p "$OUT/resumed" && mv "$OUT"/runs.tsv "$OUT"/exit.txt "$OUT"/gpu.csv "$OUT/resumed/" 2>/dev/null
fi
runs="$OUT/runs.tsv"
printf 'mock\tpositions\tseed\texit\tseconds\tstart_utc\n' > "$runs"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 5 > "$OUT/gpu.csv" 2>&1 &
monitor=$!

status=0
for seed in $seeds; do
    for spec in "$@"; do
        IFS=: read -r key first last <<< "$spec"
        left=$(( deadline - $(date +%s) ))
        if [ "$left" -lt 120 ]; then
            printf '%s\t%s\t%s\tskipped\t\t\n' "$key" "$first:$last" "$seed" >> "$runs"; status=1; continue
        fi
        start=$(date -u +%FT%TZ); s=$(date +%s)
        srun --ntasks=1 --cpus-per-task=128 --cpu-bind=cores --gpus-per-task=4 --gpu-bind=none \
            python -B "$KIT_ROOT/kit/run_mock.py" --mock "$key" --positions "$first:$last" \
            --out "$OUT/$key/seed-$seed" --backend a100 --workers-per-gpu "${MOCK_WORKERS_PER_GPU:-12}" \
            --voigt-backend "${MOCK_VOIGT_BACKEND:-numpy}" --seed "$seed" \
            --stop-after-minutes "$(( left / 60 - 2 ))" >> "$OUT/$key-seed-$seed.log" 2>&1
        rc=$?
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$key" "$first:$last" "$seed" "$rc" "$(( $(date +%s) - s ))" "$start" >> "$runs"
        echo "mock: $key $first:$last seed=$seed exit=$rc after $(( $(date +%s) - t0 )) s"
        [ "$rc" -eq 0 ] || status=1
    done
done
kill "$monitor" 2>/dev/null
printf 'status=%s\nelapsed_s=%s\nend=%s\n' "$status" "$(( $(date +%s) - t0 ))" "$(date -u +%FT%TZ)" > "$OUT/exit.txt"
chmod -R g+rX,o-rwx "$OUT" "$OUT".* 2>/dev/null
exit "$status"
