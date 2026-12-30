#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --cpus-per-task=192
#SBATCH --time=01:00:00
#SBATCH --job-name=lemur_l2_rerank
#SBATCH --output=/scratch/liming76/lemur_lotte/logs/lemur_l2_rerank-%j.out
set -eo pipefail
module load python/3.12
source /scratch/liming76/lotte_colbert/venv/bin/activate
cd /scratch/liming76/lemur_lotte
export PYTHONPATH=$PWD:$PWD/pylibs
python eval_rerank_l2.py --cands /scratch/liming76/lemur_lotte/run_l2/mips_candidates.npz --ks 100,1000,5000 --threads 1
