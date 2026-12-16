#!/bin/bash
# G-MA1: controlled-seed, full-grid M1-M4 parity of the Finder against the legacy estimator.
#
# What it shows: numerical equivalence. On four synthetic sightlines (one absorber, a separated
# pair, a blended pair, a strong+weak pair) the frozen Finder must reproduce the legacy ladder
# bitwise: M1-M4 evidences, every per-sample log likelihood, the resampled partner indices, the
# best evaluated tuple and the selected model. The existing M2 control test runs alongside as a
# regression check of the shared reference set-up.
# What it does not show: that the legacy M2-M4 estimator recovers the right number of absorbers.
# That is the scientific-validity part of gate G-MA (steps G-MA2..G-MA5), still open.
#
# Code under test: the frozen Finder implementation (PYTHONPATH = FINDER_CHECKOUT/src). Only the
# test file comes from the G-MA1 branch (the working directory); bin/submit.sh refuses the job if
# that branch changes src/ or parity/. Reference: the deployed Nevis source, read-only.
#
# Resources (PI-approved cap 0.1 CPU node-hours): shared QOS, 32 hardware threads (1/8 node) for at
# most 45 min, set on the sbatch command line from pins.env by bin/submit.sh. Five concurrent steps,
# 6 threads and 11 GB each (an explicit step memory, so concurrent steps do not wait for each other).
#SBATCH --job-name=gpdla-gma1
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -uo pipefail
t0=$(date +%s)
: "${KIT_ROOT:?submit through bin/submit.sh}"
: "${KIT_CPU_OUT_ROOT:?}"
# shellcheck source=/dev/null
source "$KIT_ROOT/pins.env"
limit_s=$(( $(echo "$GMA1_WALLTIME" | awk -F: '{print $1*3600 + $2*60 + $3}') ))
deadline=$(( t0 + limit_s - 120 ))
OUT="$KIT_CPU_OUT_ROOT/$SLURM_JOB_ID"
mkdir -p "$OUT"
KIT_RUNTIME_DIR="$OUT/runtime" bash "$KIT_ROOT/bin/runtime_probe.sh"
{
    echo "finder_checkout=$FINDER_CHECKOUT"
    echo "finder_head=$(git -C "$FINDER_CHECKOUT" rev-parse HEAD)"
    echo "finder_status=$(git -C "$FINDER_CHECKOUT" status --short --untracked-files=no | tr '\n' ' ')"
    echo "test_checkout=$GMA1_CHECKOUT"
    echo "test_branch=$(git -C "$GMA1_CHECKOUT" rev-parse --abbrev-ref HEAD)"
    echo "test_commit=$(git -C "$GMA1_CHECKOUT" rev-parse HEAD)"
    echo "test_src_parity_equal_frozen=$(git -C "$GMA1_CHECKOUT" diff --quiet "$FINDER_SHA" -- src parity && echo yes || echo NO)"
    echo "test_file_sha256=$(sha256sum "$GMA1_CHECKOUT/tests/test_reference_parity.py" | cut -d' ' -f1)"
    echo "reference=$GMA1_REFERENCE"
} > "$OUT/revision.txt"
( cd "$GMA1_REFERENCE/gpy_dla_detection" && sha256sum dla_gp.py null_gp.py voigt.py set_parameters.py \
    bayesian_model_selection.py model_priors.py dla_samples.py ) > "$OUT/reference-sha256.txt"

export PYTHONPATH="$FINDER_CHECKOUT/src" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export GP_DLA_FINDER_REFERENCE="$GMA1_REFERENCE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$GMA1_CHECKOUT"

file=tests/test_reference_parity.py
ladder=test_the_full_grid_ladder_matches_the_reference_through_m4
tests=(
    "m2-control:$file::test_the_one_dla_control_matches_the_reference_ladder"
    "classical-dla-mid-z:$file::$ladder[classical-dla-mid-z]"
    "two-separated-dlas:$file::$ladder[two-separated-dlas]"
    "two-blended-dlas:$file::$ladder[two-blended-dlas]"
    "strong-plus-weak:$file::$ladder[strong-plus-weak]"
)
printf 'name\texit\tseconds\n' > "$OUT/results.tsv"
pids=() names=() starts=()
for entry in "${tests[@]}"; do
    name=${entry%%:*} node=${entry#*:}
    s=$(date +%s)
    timeout $(( deadline - s )) srun --exact --ntasks=1 --cpus-per-task=6 --mem=11G --cpu-bind=cores \
        python -m pytest -p no:cacheprovider -s -m "needs_reference and slow" \
        --basetemp="$OUT/tmp-$name" --junitxml="$OUT/$name.xml" "$node" \
        > "$OUT/$name.log" 2>&1 &
    pids+=($!) names+=("$name") starts+=("$s")
done
status=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; rc=$?
    printf '%s\t%s\t%s\n' "${names[$i]}" "$rc" "$(( $(date +%s) - ${starts[$i]} ))" >> "$OUT/results.tsv"
    [ "$rc" -eq 0 ] || status=1
done
rm -rf "$OUT"/tmp-*/*/model.h5 2>/dev/null   # regenerated test input; its sha256 is in the logs
( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum ) > "$OUT/SHA256SUMS"
echo "G-MA1 finished: status=$status elapsed=$(( $(date +%s) - t0 ))s"
exit "$status"
