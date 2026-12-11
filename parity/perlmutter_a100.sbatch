#!/bin/bash
#SBATCH --job-name=gpdla-a100
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the Finder checkout}"
out="${SCRATCH:?}/gp-dla-a100/${SLURM_JOB_ID:?}"
mkdir -p "$(dirname "$out")"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# One Slurm task sees all four cards and all physical CPU cores for its worker pool.
scontrol show job "$SLURM_JOB_ID" > "$out.slurm.txt"
git rev-parse HEAD > "$out.revision.txt"
git status --short >> "$out.revision.txt"
# Nsight creates intermediate files in its working directory. Use the node's
# scratch allocation while importing the exact checkout named in PYTHONPATH.
cd "$(dirname "$out")"
srun --ntasks=1 --cpus-per-task=128 --cpu-bind=cores --gpus-per-task=4 --gpu-bind=none \
    python -m parity.a100_grid --out "$out" "$@"
