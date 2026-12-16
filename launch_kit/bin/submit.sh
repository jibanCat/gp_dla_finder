#!/bin/bash
# submit.sh — the only kit entry point that calls sbatch. Dry-run unless --submit.
#
#   bin/submit.sh --kind smoke  [--submit]   # kit smoke wrapper (debug, 20 min)
#   bin/submit.sh --kind a100   [--submit]   # frozen parity/perlmutter_a100.sbatch, unmodified
#   bin/submit.sh --kind cpu    [--submit]   # CPU-node baseline (debug, 30 min)
#   bin/submit.sh --kind gma1   [--submit]   # G-MA1 M1-M4 reference parity (shared CPU, <= 0.1 node-h)
#   bin/submit.sh --kind packing [--submit]  # frozen A100 script on the worker-packing grid (debug, 30 min)
#
# Repeatable kinds of the two development tracks (fifth PI ruling; each has its own budget pool):
#   bin/submit.sh --kind voigt|mock --script S --time H:MM:SS [--qos debug|regular] [--finder frozen|voigt] \
#                 [--submit] [-- script arguments]                        # one exclusive GPU node
#   bin/submit.sh --kind voigt-cpu|mock-cpu --script S --time H:MM:SS [--cpus N] ...   # CPU node: debug
#                 (exclusive) by default, shared QOS with N hardware threads when --cpus is given
# S is a kit script (slurm/NAME.sbatch) or a path inside the Finder checkout the job runs from
# (parity/perlmutter_a100.sbatch). --finder names that checkout: the frozen one, or the pinned torch
# Voigt branch (VOIGT_CHECKOUT at VOIGT_SHA; the default for the voigt kinds).
#
# Departures from the frozen PR #4 submission, all recorded in the run's .submit.env:
#   * SCRATCH is set to the one PI-approved PSCRATCH campaign subdirectory (PSCRATCH_RUN_ROOT), so the
#     frozen output lands on Lustre as the protocol expects; bin/archive_run.sh then copies it to CFS;
#   * -o sends the Slurm log to the CFS archive (the default would dirty the Finder checkout);
#   * SLURM_TASK_PROLOG runs bin/runtime_probe.sh before the srun task (files only);
#   * the runtime is module pytorch/2.13.0 + a thin venv (astropy, fitsio).
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=/dev/null
source "$KIT/pins.env"

kind="" ; submit=0 ; job_script="" ; job_time="" ; job_qos="" ; job_cpus="" ; finder="" ; script_args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --kind) kind="$2"; shift 2 ;;
        --submit) submit=1; shift ;;
        --script) job_script="$2"; shift 2 ;;
        --time) job_time="$2"; shift 2 ;;
        --qos) job_qos="$2"; shift 2 ;;
        --cpus) job_cpus="$2"; shift 2 ;;
        --finder) finder="$2"; shift 2 ;;
        --) shift; script_args=("$@"); break ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
track=0
case "$kind" in
    smoke|a100|cpu|gma1|packing) ;;
    voigt|mock|voigt-cpu|mock-cpu) track=1
        [ -n "$job_script" ] && [[ "$job_time" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]] || { echo "--script and --time H:MM:SS required" >&2; exit 2; }
        [ -n "$finder" ] || { case "$kind" in voigt*) finder=voigt ;; *) finder=frozen ;; esac; }
        case "$finder" in frozen|voigt) ;; *) echo "--finder frozen|voigt" >&2; exit 2 ;; esac ;;
    *) echo "--kind smoke|a100|cpu|gma1|packing|voigt|mock|voigt-cpu|mock-cpu required" >&2; exit 2 ;;
esac

die() { echo "REFUSED: $*" >&2; exit 1; }

# 1. a clean submitting environment: nothing that could silently override the job request
bad=$(env | cut -d= -f1 | grep -E '^(SBATCH_|SALLOC_|SRUN_|SLURM_|SQUEUE_)' || true)
[ -z "$bad" ] || die "submitting shell carries Slurm variables: $(echo $bad)"
case "$(hostname)" in login*) ;; *) die "submit from a login node" ;; esac

# 2. the pinned runtime
type module >/dev/null 2>&1 || source "${LMOD_PKG:-/usr/share/lmod/lmod}/init/bash"
# shellcheck source=/dev/null
source "$RUNTIME_ACTIVATE" >/dev/null
[ "$(command -v python)" = "$RUNTIME_VENV/bin/python" ] || die "python is $(command -v python), expected $RUNTIME_VENV/bin/python"
pyver=$(python -c 'import platform; print(platform.python_version())')
torchver=$(python -c 'import torch; print(torch.__version__)')
[ "$pyver" = "$RUNTIME_PYTHON_EXPECTED" ] || die "python $pyver != $RUNTIME_PYTHON_EXPECTED"
[ "$torchver" = "$RUNTIME_TORCH_EXPECTED" ] || die "torch $torchver != $RUNTIME_TORCH_EXPECTED"
command -v nsys >/dev/null || die "nsys not on PATH"

# 3. the frozen Finder checkout
cd "$FINDER_CHECKOUT"
[ "$(git rev-parse HEAD)" = "$FINDER_SHA" ] || die "Finder HEAD $(git rev-parse HEAD) != $FINDER_SHA"
[ -z "$(git status --short)" ] || die "Finder checkout is not clean: $(git status --short | head -5)"
check_sha() { [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ] || die "sha256 mismatch: $1"; }
check_sha "$FINDER_MANIFEST_REL" "$FINDER_MANIFEST_SHA256"
check_sha parity/likelihood_tolerances.py "$FINDER_TOLERANCES_SHA256"
check_sha parity/perlmutter_a100.sbatch "$FINDER_A100_SBATCH_SHA256"
if [ "$kind" = gma1 ]; then
    # only the test file may differ from the frozen commit; the implementation imported is the frozen one
    g=(git -C "$GMA1_CHECKOUT")
    [ "$("${g[@]}" rev-parse --abbrev-ref HEAD)" = "$GMA1_BRANCH" ] || die "$GMA1_CHECKOUT is not on $GMA1_BRANCH"
    [ -z "$("${g[@]}" status --short)" ] || die "$GMA1_CHECKOUT is not clean"
    "${g[@]}" diff --quiet "$FINDER_SHA" -- src parity || die "$GMA1_BRANCH changes src/ or parity/"
    [ -d "$GMA1_REFERENCE/gpy_dla_detection" ] || die "reference $GMA1_REFERENCE has no gpy_dla_detection"
fi

finder_sha="$FINDER_SHA"
if [ "$finder" = voigt ]; then
    # the pinned torch Voigt branch: the job imports this checkout instead of the frozen one
    g=(git -C "$VOIGT_CHECKOUT")
    [ "$("${g[@]}" rev-parse --abbrev-ref HEAD)" = "$VOIGT_BRANCH" ] || die "$VOIGT_CHECKOUT is not on $VOIGT_BRANCH"
    [ "$("${g[@]}" rev-parse HEAD)" = "$VOIGT_SHA" ] || die "$VOIGT_CHECKOUT HEAD != VOIGT_SHA $VOIGT_SHA"
    [ -z "$("${g[@]}" status --short)" ] || die "$VOIGT_CHECKOUT is not clean"
    cd "$VOIGT_CHECKOUT"
    check_sha parity/perlmutter_a100.sbatch "$FINDER_A100_SBATCH_SHA256"
    finder_sha="$VOIGT_SHA"
fi

# 4. the job request
cap=""
# target = where the CFS record goes (Slurm log, .submit.env, later the archive); scratch = in-job output
case "$kind" in
    smoke) target="$SMOKE_ARCHIVE"; account="$GPU_ACCOUNT"; script="$KIT/slurm/a100_smoke.sbatch"; extra=() ;;
    a100)  target="$A100_ARCHIVE";  account="$GPU_ACCOUNT"; script="parity/perlmutter_a100.sbatch"; extra=() ;;
    # the frozen script and driver, unmodified: only the QOS, wall time and the grid arguments differ
    packing) target="$PACKING_ARCHIVE"; account="$GPU_ACCOUNT"; script="parity/perlmutter_a100.sbatch"
           extra=(-q "$PACKING_QOS" -t "$PACKING_WALLTIME" -J gpdla-packing)
           # shellcheck disable=SC2206  # PACKING_ARGS is a pinned, space-separated argument list
           script_args=($PACKING_ARGS) ;;
    cpu)   target="$CPU_BASELINE_ROOT"; account="$CPU_ACCOUNT"; script="$KIT/slurm/cpu_baseline.sbatch"; extra=() ;;
    gma1)  target="$GMA1_ROOT"; account="$CPU_ACCOUNT"; script="$KIT/slurm/gma1_parity.sbatch"
           extra=(-q "$GMA1_QOS" -c "$GMA1_CPUS" -t "$GMA1_WALLTIME") ;;
    voigt|mock|voigt-cpu|mock-cpu)
           case "$kind" in voigt*) target="$VOIGT_ROOT" ;; *) target="$MOCK_ROOT" ;; esac
           if [ -f "$KIT/$job_script" ]; then script="$KIT/$job_script"; else script="$job_script"; fi
           [ -f "$script" ] || die "no job script $job_script in the kit or in $(pwd -P)"
           fraction=1
           case "$kind" in
               *-cpu) account="$CPU_ACCOUNT"
                      if [ -n "$job_cpus" ]; then
                          [ -z "$job_qos" ] || die "--cpus selects the shared QOS; do not also give --qos"
                          extra=(-q shared -c "$job_cpus" -t "$job_time"); fraction="$job_cpus/256"
                      else
                          extra=(-q "${job_qos:-debug}" -t "$job_time")
                      fi ;;
               *)     account="$GPU_ACCOUNT"; extra=(-q "${job_qos:-debug}" -t "$job_time") ;;
           esac
           extra+=(-J "gpdla-$kind")
           # one node for the requested wall time, times the node fraction of a shared job
           cap=$(python -c "h,m,s=map(int,'$job_time'.split(':')); print(f'{(h+m/60+s/3600)*($fraction):.4f}')") ;;
esac
case "$target" in "$WRITE_ROOT_CFS"/*) ;; *) die "target $target outside the CFS write root" ;; esac
[ -d "$target" ] && [ -w "$target" ] || die "target $target missing or not writable"
log="$target/slurm-%j.out"
export KIT_ROOT="$KIT"
if [ "$kind" = cpu ] || [ "$kind" = gma1 ] || [ "$kind" = voigt-cpu ] || [ "$kind" = mock-cpu ]; then
    export KIT_CPU_OUT_ROOT="$target"
    unset SLURM_TASK_PROLOG
else
    # exactly the one approved PSCRATCH subdirectory, nothing above or beside it
    [ "$PSCRATCH_RUN_ROOT" = "$WRITE_ROOT_PSCRATCH" ] || die "PSCRATCH_RUN_ROOT differs from WRITE_ROOT_PSCRATCH"
    case "$PSCRATCH_RUN_ROOT" in <approved scratch subdirectory>) ;; *) die "unexpected PSCRATCH_RUN_ROOT $PSCRATCH_RUN_ROOT" ;; esac
    [ -d "$PSCRATCH_RUN_ROOT" ] && [ -w "$PSCRATCH_RUN_ROOT" ] || die "$PSCRATCH_RUN_ROOT missing or not writable"
    export SCRATCH="$PSCRATCH_RUN_ROOT"
    export SLURM_TASK_PROLOG="$KIT/bin/runtime_probe.sh"
fi
cmd=(sbatch --parsable -A "$account" -o "$log" "${extra[@]}" "$script" "${script_args[@]}")

echo "kind=$kind  kit=$(git -C "$KIT" rev-parse --short HEAD 2>/dev/null)$( [ -n "$(git -C "$KIT" status --short)" ] && echo '+dirty')"
echo "finder=$finder_sha (clean)  python=$pyver torch=$torchver${cap:+  cap=$cap node-hours}"
echo "cwd=$(pwd -P)"
echo "SCRATCH=${SCRATCH:-<unchanged>}  KIT_CPU_OUT_ROOT=${KIT_CPU_OUT_ROOT:-}  SLURM_TASK_PROLOG=${SLURM_TASK_PROLOG:-<unset>}"
echo "command: ${cmd[*]}"
if [ "$submit" -ne 1 ]; then
    echo "dry run (add --submit to check the budget and submit)"
    exit 0
fi

# 5. budget check, submission, ledger
[ -z "$(git -C "$KIT" status --short)" ] || die "kit worktree is dirty; commit first so the run names its kit"
python "$KIT/bin/budget.py" check --kind "$kind" ${cap:+--cap "$cap"} || die "budget check denied"
jobid=$("${cmd[@]}")
jobid="${jobid%%;*}"
python "$KIT/bin/budget.py" record --kind "$kind" --job "$jobid" ${cap:+--cap "$cap"} \
    --note "kit $(git -C "$KIT" rev-parse HEAD) finder $finder_sha"
{
    echo "utc=$(date -u +%FT%TZ)"; echo "job=$jobid"; echo "kind=$kind"
    echo "kit_commit=$(git -C "$KIT" rev-parse HEAD)"; echo "finder_commit=$finder_sha"
    echo "submit_cwd=$(pwd -P)"; echo "account=$account"; echo "script=$script"
    echo "command=${cmd[*]}"; echo "SCRATCH=${SCRATCH:-}"; echo "KIT_CPU_OUT_ROOT=${KIT_CPU_OUT_ROOT:-}"
    echo "SLURM_TASK_PROLOG=${SLURM_TASK_PROLOG:-}"; echo "python=$(command -v python) $pyver"; echo "torch=$torchver"
    echo "LOADEDMODULES=${LOADEDMODULES:-}"
} > "$target/$jobid.submit.env"
echo "submitted job $jobid"
