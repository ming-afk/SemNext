#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --time=00:30:00
#SBATCH --job-name=lemur_l2_metric
#SBATCH --output=/scratch/liming76/lemur_lotte/logs/lemur_l2_metric-%j.out
set -eo pipefail
module load python/3.12
source /scratch/liming76/lotte_colbert/venv/bin/activate
cd /scratch/liming76/lemur_lotte
export PYTHONPATH=$PWD:$PWD/pylibs
export OMP_NUM_THREADS=192
python eval_retrieval_metric_l2.py --run /scratch/liming76/lemur_lotte/run_l2 --gt /scratch/liming76/lemur_lotte/l2_gt.npz --kmax 5000 --device cpu
