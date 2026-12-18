#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --time=00:20:00
#SBATCH --job-name=pca_sweep_smoke
#SBATCH --output=/scratch/liming76/pqopt/pca_sweep_smoke-%j.out
set -eo pipefail
module load gcc/14.3
ROOT=/scratch/liming76/lotte_colbert
W=/scratch/liming76/pqopt
SUB=$W/random300_3148240
export OMP_NUM_THREADS=192 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active
M="hnsw_ta_pq32_m0,hnsw_ta_pca32_int8_cascade_m0,hnsw_ta_pca48_int8_cascade_m0,hnsw_ta_pca64_int8_cascade_m0,hnsw_ta_pca80_int8_cascade_m0,hnsw_ta_pca96_int8_cascade_m0,hnsw_ta_pca112_int8_cascade_m0,hnsw_ta_pca128_int8_cascade_m0"
srun --cpu-bind=none "$W/chamfer_bench_pqopt" \
  --directory "$ROOT" \
  --kmeans-centroids "$ROOT/layout/kmeans262144_centroids.f32" \
  --kmeans-assignment "$ROOT/layout/kmeans262144_assignment.i32" \
  --queries "$SUB/queries_random.fbin" \
  --ground-truth-passages "$SUB/ground_truth_passages_random.i32" \
  --ground-truth-scores "$SUB/ground_truth_scores_random.f32" \
  --methods "$M" --k 10,100 --queries-limit 5 --output "$W/sweep_smoke_$SLURM_JOB_ID.tsv"
echo SMOKE_DONE
