#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --job-name=lemur_l2_train
#SBATCH --output=/scratch/liming76/lemur_lotte/logs/lemur_l2_train-%j.out
set -eo pipefail
module load python/3.12
source /scratch/liming76/lotte_colbert/venv/bin/activate
cd /scratch/liming76/lemur_lotte
export PYTHONPATH=$PWD:$PWD/pylibs
export OMP_NUM_THREADS=16
python train_lemur_l2.py --out /scratch/liming76/lemur_lotte/run_l2 --epochs 100
