#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --cpus-per-task=192
#SBATCH --time=00:30:00
#SBATCH --job-name=lemur_l2_glass1
#SBATCH --output=/scratch/liming76/lemur_lotte/logs/lemur_l2_glass1-%j.out
set -eo pipefail
module load python/3.12
source /scratch/liming76/lotte_colbert/venv/bin/activate
cd /scratch/liming76/lemur_lotte
export PYTHONPATH=$PWD:$PWD/pylibs
python eval_glass_single.py --run /scratch/liming76/lemur_lotte/run_l2 --threads 192 --efs 64,256 --out /scratch/liming76/lemur_lotte/run_l2/glass_single.json
