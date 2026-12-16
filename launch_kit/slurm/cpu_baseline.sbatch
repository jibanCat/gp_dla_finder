#!/bin/bash
# Fair CPU baseline for the PR #4 A100 qualification (PI-authorized: up to 1 CPU node-hour).
# The frozen Finder's own runner (parity.public_desi_benchmark) on an exclusive Perlmutter CPU
# node (2x AMD EPYC 7763, 128 cores / 256 hardware threads), on the identical workload as the
# A100 grid: the eight representative DR1 targets, repeated, each completion validated against
# gold (discrete decisions, ordered grid tuple, FITS readback). One BLAS/Torch thread per worker,
# as on the GPU node. Plus the frozen single-worker stage profiles (scalar, Torch CPU) that give
# per-stage time and call counts at identical work.
#SBATCH --job-name=gpdla-cpu-baseline
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --exclusive
#SBATCH --time=00:30:00

set -uo pipefail
t0=$(date +%s)
deadline=$(( t0 + 30 * 60 - 90 ))
: "${KIT_ROOT:?submit through bin/submit.sh}"
: "${KIT_CPU_OUT_ROOT:?}"
FINDER="${SLURM_SUBMIT_DIR:?}"
OUT="$KIT_CPU_OUT_ROOT/$SLURM_JOB_ID"
mkdir -p "$OUT"
KIT_RUNTIME_DIR="$OUT/runtime" bash "$KIT_ROOT/bin/runtime_probe.sh"
( cd "$FINDER" && git rev-parse HEAD && git status --short ) > "$OUT/finder-revision.txt" 2>&1
export PYTHONPATH="$FINDER/src:$FINDER${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
cd "$OUT"
runs="$OUT/runs.tsv"
printf 'name\tkind\tbackend\tworkers\tbatch\trepeats\texit\tinvocation_seconds\tstart_utc\n' > "$runs"

run() {  # name kind backend workers batch repeats
    local name=$1 kind=$2 backend=$3 workers=$4 batch=$5 repeats=$6
    local left=$(( deadline - $(date +%s) ))
    if [ "$left" -lt 60 ]; then
        printf '%s\t%s\t%s\t%s\t%s\t%s\tskipped\t\t\n' "$name" "$kind" "$backend" "$workers" "$batch" "$repeats" >> "$runs"
        return
    fi
    local s e rc start
    start=$(date -u +%FT%TZ); s=$(date +%s.%N)
    if [ "$kind" = stage ]; then
        timeout "$left" srun --ntasks=1 --cpus-per-task=256 --cpu-bind=cores \
            python -m parity.profile_desi_stages --backend "$backend" --out "$OUT/$name" \
            > "$OUT/$name.log" 2>&1
    else
        timeout "$left" srun --ntasks=1 --cpus-per-task=256 --cpu-bind=cores \
            python -m parity.public_desi_benchmark --whole-node --backend "$backend" \
            --workers "$workers" --batch-size "$batch" --repeats "$repeats" --out "$OUT/$name" \
            > "$OUT/$name.log" 2>&1
    fi
    rc=$?; e=$(date +%s.%N)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$kind" "$backend" "$workers" "$batch" "$repeats" "$rc" \
        "$(python -c "print(round($e - $s, 3))")" "$start" >> "$runs"
}

# Most informative first; each later run is skipped if the wall clock runs short.
run torch-w128-b128-t1   bench torch-cpu 128 128 256
run scalar-w128-t1       bench scalar    128 128 256
run stage-scalar         stage scalar      1   0   0
run stage-torch-cpu      stage torch-cpu   1   0   0
run torch-w256-b128-t1   bench torch-cpu 256 128 256
run scalar-w256-t1       bench scalar    256 128 256
run torch-w128-b128-t2   bench torch-cpu 128 128 256
run torch-w256-b128-t2   bench torch-cpu 256 128 256

printf 'elapsed_s=%s\nend=%s\n' "$(( $(date +%s) - t0 ))" "$(date -u +%FT%TZ)" > "$OUT/exit.txt"
chmod -R g+rX,o-rwx "$OUT" 2>/dev/null
exit 0
