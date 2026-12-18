#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --time=00:20:00
#SBATCH --job-name=pq_sweep_smoke
#SBATCH --output=/scratch/liming76/pqopt/pq_sweep_smoke-%j.out
set -eo pipefail
module load gcc/14.3
ROOT=/scratch/liming76/lotte_colbert
W=/scratch/liming76/pqopt
SUB=$W/random300_3148240
export OMP_NUM_THREADS=192 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active
# PQ32 optimization arms: flat baseline + cluster-skip + progressive + both (the PCA techniques ported to PQ).
M="hnsw_ta_pq32_m0,hnsw_ta_pq32_cluster_m0,hnsw_ta_pq32_prog_m0,hnsw_ta_pq32_both_m0"
srun --cpu-bind=none "$W/chamfer_bench_pqopt" \
  --directory "$ROOT" \
  --kmeans-centroids "$ROOT/layout/kmeans262144_centroids.f32" \
  --kmeans-assignment "$ROOT/layout/kmeans262144_assignment.i32" \
  --queries "$SUB/queries_random.fbin" \
  --ground-truth-passages "$SUB/ground_truth_passages_random.i32" \
  --ground-truth-scores "$SUB/ground_truth_scores_random.f32" \
  --methods "$M" --k 10,100 --queries-limit 5 --output "$W/pq_sweep_smoke_$SLURM_JOB_ID.tsv"
echo PQ_SWEEP_SMOKE_DONE
