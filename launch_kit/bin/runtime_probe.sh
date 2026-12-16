#!/bin/bash
# runtime_probe.sh — record the runtime environment, hardware and resolved paths from INSIDE a
# Slurm job. Writes files only; prints nothing on stdout and always exits 0.
#
# Two uses:
#   1. as an srun task prolog, so the frozen PR #4 sbatch runs byte-for-byte unchanged:
#        export SLURM_TASK_PROLOG=<kit>/bin/runtime_probe.sh     (before `sbatch`)
#      srun parses a task prolog's stdout for "export NAME=value" lines, so this script must
#      never write to stdout; everything goes to files.
#   2. directly from a kit batch script: bash runtime_probe.sh
#
# Output: ${KIT_RUNTIME_DIR:-$SCRATCH/gp-dla-a100/$SLURM_JOB_ID.runtime}/step-<step id>/
# (a sibling of the frozen output directory, which a100_grid creates with exist_ok=False).

exec </dev/null >/dev/null 2>&1
set +e
umask 0027

job="${SLURM_JOB_ID:-nojob}"
step="${SLURM_STEP_ID:-batch}"
[ "$step" = "4294967294" ] && step=batch
root="${KIT_RUNTIME_DIR:-${SCRATCH:-/nonexistent}/gp-dla-a100/${job}.runtime}"
dir="$root/step-${step}-task-${SLURM_PROCID:-0}"
mkdir -p "$dir" || exit 0
log="$dir/probe.log"
T() { timeout "${2:-120}" bash -c "$1"; }   # bounded command
rec() { local name="$1"; shift; { echo "# $(date -u +%FT%TZ) :: $*"; T "$*" 180; echo "# exit=$?"; } >"$dir/$name" 2>&1; }

{
  echo "probe_version=1"
  echo "utc_start=$(date -u +%FT%TZ)"
  echo "hostname=$(hostname)"
  echo "job=$job step=$step procid=${SLURM_PROCID:-} localid=${SLURM_LOCALID:-}"
  echo "cwd=$(pwd -P)"
  echo "uid=$(id -u) gid=$(id -g) groups=$(id -Gn)"
  echo "SCRATCH=${SCRATCH:-} resolved=$(readlink -f "${SCRATCH:-/nonexistent}" 2>/dev/null)"
  echo "expected_frozen_out=${SCRATCH:-}/gp-dla-a100/${job}"
  echo "SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-}"
  echo "VIRTUAL_ENV=${VIRTUAL_ENV:-}"
  echo "python=$(command -v python) nsys=$(command -v nsys) nvidia_smi=$(command -v nvidia-smi)"
} >"$log" 2>&1

# Environment (secrets redacted by name)
env | sort | sed -E 's/^([^=]*(TOKEN|SECRET|PASSW|PASSWD|API_KEY|PRIVATE|CREDENTIAL)[^=]*)=.*/\1=<redacted>/I' >"$dir/env.txt"

# Hardware and OS
rec os.txt "uname -a; cat /etc/os-release"
rec cpu.txt "lscpu; echo; nproc; echo; taskset -cp \$\$; echo; grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status"
rec memory.txt "free -b; echo; cat /proc/meminfo | head -20"
rec numa.txt "command -v numactl >/dev/null && numactl -H || echo 'numactl not available'"
rec nvidia-smi-q.txt "nvidia-smi -q"
rec nvidia-smi-query.txt "nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,memory.total,driver_version,vbios_version,ecc.mode.current,clocks.max.sm,clocks.max.memory,power.limit,persistence_mode,compute_mode --format=csv"
rec nvidia-smi-topo.txt "nvidia-smi topo -m"
rec nsys-version.txt "nsys --version"
rec mounts.txt "stat -f -c 'type=%T path=%n' '${SCRATCH:-/nonexistent}' '${SLURM_SUBMIT_DIR:-/nonexistent}' '${VIRTUAL_ENV:-/nonexistent}'; df -h '${SCRATCH:-/nonexistent}'"
rec modules.txt "echo LOADEDMODULES=\$LOADEDMODULES | tr ':' '\n'"

# Frozen engine identity, as seen from the job
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/.git" -o -f "$SLURM_SUBMIT_DIR/.git" ]; then
  rec finder-revision.txt "cd '$SLURM_SUBMIT_DIR' && git rev-parse HEAD && echo '--- status --short:' && git status --short && echo '--- end status' && sha256sum tests/data/desi_dr1_gp/manifest.json parity/likelihood_tolerances.py parity/perlmutter_a100.sbatch"
fi

# Python stack, CUDA devices and an FP64 sanity check on every visible GPU
rec pip-freeze.txt "python -m pip list --format=freeze --disable-pip-version-check"
# python.json is pure JSON (no header line), written by the companion script
timeout 300 python -I "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/runtime_probe.py" >"$dir/python.json" 2>"$dir/python.err"
echo "python_probe_exit=$?" >>"$log"

echo "utc_end=$(date -u +%FT%TZ)" >>"$log"
chmod -R g+rX,o-rwx "$root" 2>/dev/null
exit 0
