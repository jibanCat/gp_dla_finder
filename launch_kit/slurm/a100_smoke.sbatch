#!/bin/bash
# Kit smoke test for the frozen PR #4 A100 protocol (PI-authorized: debug QOS, 20 min, 1 node).
# Resources mirror parity/perlmutter_a100.sbatch at 963b4fd except --qos/--time/--job-name.
#SBATCH --job-name=gpdla-a100-smoke
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:20:00
#
# Submit only through bin/submit.sh (it sets SCRATCH, KIT_ROOT, SLURM_TASK_PROLOG and checks
# the frozen checkout and the budget). Stages:
#   1. runtime probe in the batch step (environment, hardware, resolved paths);
#   2. the frozen perlmutter_a100.sbatch body, run unchanged with bash, on a reduced grid
#      (1 worker/GPU, batch 128, 1 repeat, 1 diagnostic repeat): exercises the sample parity
#      test, the 11-spectrum CUDA replay, both timed trials, the confirmation, nsys profiling
#      and the sqlite export, plus the srun task-prolog probe used for the real run;
#   3. non-gating: kit stage profile on one A100 (call counts and inclusive times).

set -uo pipefail
t0=$(date +%s)
: "${KIT_ROOT:?submit through bin/submit.sh}"
: "${SLURM_SUBMIT_DIR:?}"
: "${SCRATCH:?}"
FINDER="$SLURM_SUBMIT_DIR"
OUT="$SCRATCH/gp-dla-a100/$SLURM_JOB_ID"
KITOUT="$OUT.kit"
mkdir -p "$KITOUT"
echo "smoke: job=$SLURM_JOB_ID host=$(hostname) start=$(date -u +%FT%TZ) OUT=$OUT"

# 1. batch-step probe (the srun step gets its own record from the task prolog)
bash "$KIT_ROOT/bin/runtime_probe.sh"
echo "smoke: probe done after $(( $(date +%s) - t0 )) s"

# 2. frozen protocol body, reduced grid
bash "$FINDER/parity/perlmutter_a100.sbatch" \
    --workers-per-gpu 1 --batch-sizes 128 --repeats 1 --diagnostic-repeats 1
rc_grid=$?
echo "smoke: frozen grid exit=$rc_grid after $(( $(date +%s) - t0 )) s"

# 3. non-gating kit stage profile on one A100, bounded by the remaining wall time
left=$(( 20 * 60 - ( $(date +%s) - t0 ) - 120 ))
rc_stage=skipped
if [ "$left" -gt 180 ]; then
    (
        export PYTHONPATH="$FINDER/src:$FINDER${PYTHONPATH:+:$PYTHONPATH}"
        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
        cd "$KITOUT" && timeout "$left" srun --ntasks=1 --cpus-per-task=128 --cpu-bind=cores \
            --gpus-per-task=4 --gpu-bind=none env CUDA_VISIBLE_DEVICES=0 \
            python "$KIT_ROOT/kit/stage_profile.py" --backend a100 --batch-size 128 \
            --out "$KITOUT/stage-a100-b128" > "$KITOUT/stage-a100-b128.log" 2>&1
    )
    rc_stage=$?
fi
echo "smoke: stage profile exit=$rc_stage after $(( $(date +%s) - t0 )) s"
nvidia-smi --query-gpu=index,uuid,memory.used,temperature.gpu,clocks.sm --format=csv > "$KITOUT/nvidia-smi-end.csv" 2>&1
printf 'rc_grid=%s\nrc_stage=%s\nelapsed_s=%s\nend=%s\n' "$rc_grid" "$rc_stage" "$(( $(date +%s) - t0 ))" "$(date -u +%FT%TZ)" > "$KITOUT/exit.txt"
chmod -R g+rX,o-rwx "$OUT" "$OUT".* 2>/dev/null
exit "$rc_grid"
