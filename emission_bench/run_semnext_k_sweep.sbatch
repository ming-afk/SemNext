#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --time=02:00:00
#SBATCH --job-name=semnext_k_sweep
#SBATCH --output=logs/%x-%j.out
# Adjust account/partition/paths as needed, then: sbatch run_semnext_k_sweep.sbatch
set -euo pipefail
module load gcc/14.3
export THREADS="${THREADS:-192}"
export LAUNCHER="srun --cpu-bind=none"
export ROOT="${ROOT:-$PWD}"
exec bash ./run_semnext_k_sweep.sh
