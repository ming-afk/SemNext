#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --job-name=lemur_l2_mipsbig
#SBATCH --output=/scratch/liming76/lemur_lotte/logs/lemur_l2_mipsbig-%j.out
set -eo pipefail
module load python/3.12
source /scratch/liming76/lotte_colbert/venv/bin/activate
cd /scratch/liming76/lemur_lotte
export PYTHONPATH=$PWD:$PWD/pylibs
python mips_sweep_big.py
