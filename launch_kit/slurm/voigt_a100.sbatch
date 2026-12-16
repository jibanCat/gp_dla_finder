#!/bin/bash
# Torch Voigt backend on one A100 node: device-side tests and the frozen parity replay, then either
# single-worker timings or whole-node throughput (fifth PI ruling, Voigt budget pool).
# Resources mirror parity/perlmutter_a100.sbatch; QOS and wall time come from bin/submit.sh.
#SBATCH --job-name=gpdla-voigt
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#
# Submit only through bin/submit.sh --kind voigt (it pins the Voigt checkout, sets SCRATCH, KIT_ROOT
# and the task prolog, and checks the budget). The checkout under test is the submit directory.
#   bin/submit.sh --kind voigt --script slurm/voigt_a100.sbatch --time H:MM:SS [--submit] -- single|node|packed|host
# Both modes start with the two gates, whose status is the job's exit status:
#   tests       tests/test_torch_voigt.py with GPDLA_TEST_DEVICE=cuda
#   parity      the frozen 11-target replay, a100 backend, --voigt-backend torch, batch 256
# single: one worker, one visible GPU
#   kernel      parity.voigt_benchmark: NumPy CPU, torch CPU and torch CUDA profile builders on
#               identical float64 inputs; the host CPU is the EPYC 7763 of the CPU nodes
#   stage-*     kit/stage_profile.py, eight DR1 targets: end-to-end time per spectrum and stage
#               times for each (likelihood backend, Voigt backend) pair on this node
# node: every GPU and core
#   bench-*     parity.public_desi_benchmark --whole-node: the frozen throughput protocol (every
#               completion validated against gold, one FITS written and read back per spectrum).
#               A100 cells with the torch Voigt over workers per GPU, and two cells on the host
#               CPU (64 workers on its 64 cores) with the NumPy and the torch Voigt.
#   mock-*      kit/run_mock.py on the four mock files of stage M1 with the torch Voigt, for
#               kit/compare_mock_runs.py against the qualified NumPy-Voigt run of the same files.
# packed: the CPU kernel as a full node runs it
#   packed-*    parity.voigt_benchmark in 64 simultaneous copies (one per core of the host CPU), one
#               round per value of the CPU kernel's absorbers per call; NumPy is timed in every
#               round under the same load. Then two more A100 cells at larger batches.
# host: the two host-CPU cells of the node mode only (64 workers, NumPy and torch Voigt)
# Later steps are skipped when the wall clock runs short. Every step's status and time is in runs.tsv.

set -uo pipefail
t0=$(date +%s)
limit=$(squeue -h -j "$SLURM_JOB_ID" -o %l | awk -F: '{ if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
deadline=$(( t0 + limit - 90 ))
: "${KIT_ROOT:?submit through bin/submit.sh}"
: "${SCRATCH:?}"
FINDER="${SLURM_SUBMIT_DIR:?}"
OUT="$SCRATCH/gp-dla-a100/$SLURM_JOB_ID"
mkdir -p "$OUT"
scontrol show job "$SLURM_JOB_ID" > "$OUT.slurm.txt"
( cd "$FINDER" && git rev-parse HEAD && git status --short ) > "$OUT.revision.txt" 2>&1
bash "$KIT_ROOT/bin/runtime_probe.sh"
export PYTHONPATH="$FINDER/src:$FINDER${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
runs="$OUT/runs.tsv"
printf 'name\texit\tseconds\tstart_utc\n' > "$runs"

run() {  # name, then the command; all cores, one A100 visible
    local name=$1; shift
    local left=$(( deadline - $(date +%s) ))
    if [ "$left" -lt 60 ]; then
        printf '%s\tskipped\t\t\n' "$name" >> "$runs"; return 99
    fi
    local start s rc visible=(env CUDA_VISIBLE_DEVICES=0)
    [ -z "${CUDA_ALL:-}" ] || visible=()  # node_run: keep the four GPUs Slurm gives the step
    start=$(date -u +%FT%TZ); s=$(date +%s.%N)
    timeout "$left" srun --ntasks=1 --cpus-per-task=128 --cpu-bind=cores --gpus-per-task=4 --gpu-bind=none \
        "${visible[@]}" "$@" > "$OUT/$name.log" 2>&1
    rc=$?
    printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$(python -c "import time; print(round(time.time() - $s, 1))")" "$start" >> "$runs"
    echo "voigt: $name exit=$rc after $(( $(date +%s) - t0 )) s"
    return $rc
}

stage() {  # name backend batch voigt
    run "stage-$1" python "$KIT_ROOT/kit/stage_profile.py" --backend "$2" --batch-size "$3" \
        --voigt-backend "$4" --out "$OUT/stage-$1"
}

node_run() {  # name, then the command; the whole node
    CUDA_ALL=1 run "$@"
}

mode=${1:?single or node}
cd "$FINDER"
run tests env GPDLA_TEST_DEVICE=cuda python -m pytest tests/test_torch_voigt.py -q -p no:cacheprovider
rc_tests=$?
cd "$OUT"
run parity-b256 python -m parity.public_desi check --backend a100 --batch-size 256 --voigt-backend torch \
    --out "$OUT/parity-b256"
rc_parity=$?
case "$mode" in
single)
    run kernel python -m parity.voigt_benchmark --devices cpu cuda --samples 2048 \
        --batch-sizes 16 64 256 1024 4096 --out "$OUT/kernel"
    stage a100-torch-b256    a100      256  torch
    stage a100-torch-b1024   a100      1024 torch
    stage cpu-numpy-b128     torch-cpu 128  numpy
    stage cpu-torch-b128     torch-cpu 128  torch
    stage cpu-torch-b256     torch-cpu 256  torch
    stage a100-numpy-b256    a100      256  numpy
    stage scalar-numpy       scalar    128  numpy
    stage a100-torch-b4096   a100      4096 torch
    ;;
node)
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 5 > "$OUT/gpu.csv" 2>&1 &
    monitor=$!
    bench() {  # name, then the benchmark's backend, worker, batch and repeat arguments
        local name=$1; shift
        node_run "bench-$name" python -m parity.public_desi_benchmark --whole-node "$@" --out "$OUT/bench-$name"
    }
    # 1,024 spectra per A100 cell: long enough that every worker scores spectra after start-up
    bench a100-w12-b256  --backend a100 --workers-per-gpu 12 --batch-size 256  --repeats 128 --voigt-backend torch
    bench a100-w4-b256   --backend a100 --workers-per-gpu 4  --batch-size 256  --repeats 128 --voigt-backend torch
    bench a100-w8-b256   --backend a100 --workers-per-gpu 8  --batch-size 256  --repeats 128 --voigt-backend torch
    for spec in V306M0:1226:1228 V285M1:174:176; do
        IFS=: read -r key first last <<< "$spec"
        node_run "mock-$key" python -B "$KIT_ROOT/kit/run_mock.py" --mock "$key" --positions "$first:$last" \
            --out "$OUT/mock/$key" --backend a100 --workers-per-gpu 12 --voigt-backend torch --seed 0
    done
    bench cpu-w64-torch  --backend torch-cpu --workers 64 --batch-size 128 --repeats 32 --voigt-backend torch
    bench cpu-w64-numpy  --backend torch-cpu --workers 64 --batch-size 128 --repeats 32 --voigt-backend numpy
    bench a100-w16-b256  --backend a100 --workers-per-gpu 16 --batch-size 256  --repeats 128 --voigt-backend torch
    bench a100-w8-b1024  --backend a100 --workers-per-gpu 8  --batch-size 1024 --repeats 128 --voigt-backend torch
    kill "$monitor" 2>/dev/null
    ;;
packed)
    packed() {  # absorbers per call: 64 copies at once, each writing $OUT/packed-<n>/p<i>/
        mkdir -p "$OUT/packed-$1"
        node_run "packed-$1" bash -c 'for i in $(seq 64); do
            python -m parity.voigt_benchmark --devices cpu --samples 512 --batch-sizes 256 --repeats 3 \
                --cpu-absorbers-per-call "$1" --out "$2/p$i" > "$2/p$i.log" 2>&1 &
        done; wait' _ "$1" "$OUT/packed-$1"
    }
    for per_call in 64 1 4 16 256; do packed "$per_call"; done
    for batch in 1024 2048; do
        node_run "bench-a100-w4-b$batch" python -m parity.public_desi_benchmark --whole-node --backend a100 \
            --workers-per-gpu 4 --batch-size "$batch" --repeats 128 --voigt-backend torch --out "$OUT/bench-a100-w4-b$batch"
    done
    ;;
host)
    for voigt in torch numpy; do
        node_run "bench-cpu-w64-$voigt" python -m parity.public_desi_benchmark --whole-node --backend torch-cpu \
            --workers 64 --batch-size 128 --repeats 32 --voigt-backend "$voigt" --out "$OUT/bench-cpu-w64-$voigt"
    done
    ;;
*) echo "unknown mode $mode" >&2; exit 2 ;;
esac

nvidia-smi --query-gpu=index,uuid,memory.used,temperature.gpu --format=csv > "$OUT/nvidia-smi-end.csv" 2>&1
printf 'rc_tests=%s\nrc_parity=%s\nelapsed_s=%s\nend=%s\n' "$rc_tests" "$rc_parity" "$(( $(date +%s) - t0 ))" "$(date -u +%FT%TZ)" > "$OUT/exit.txt"
chmod -R g+rX,o-rwx "$OUT" "$OUT".* 2>/dev/null
[ "$rc_tests" -eq 0 ] && [ "$rc_parity" -eq 0 ]
