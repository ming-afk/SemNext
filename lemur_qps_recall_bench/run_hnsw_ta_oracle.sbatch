#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --job-name=hnsw_ta_oracle
#SBATCH --output=/scratch/liming76/lotte_colbert/logs/hnsw_ta_oracle-%j.out
#
# Reference l-doubling and per-query oracle-l runs (K=10) for the
# `qps_recall_l_strategies.png` plot. Both are isolated single-thread runs.
#
# 1. `hnsw_ta` starts at L=1024 and doubles until TA stops (original method).
# 2. Extract each query's final list length from run 1 and rerun with
#    `hnsw_ta_oracle --oracle-list-file ...` (one search per query at the known
#    good length). Both runs use 20 warmup queries and return 99.856% recall.
#
# Reference run: job 3199612 (2026-12-23/24 UTC, Trillium, ~2m41s).
# Binary: build `emission_bench/chamfer_bench_oracle.cpp` as `src/chamfer_bench_oracle`
# (see README). Override LOTTE_ROOT / ORACLE_BIN / OUT_DIR for another checkout.

set -eo pipefail
module load gcc/14.3

LOTTE_ROOT=${LOTTE_ROOT:-/scratch/liming76/lotte_colbert}
ORACLE_BIN=${ORACLE_BIN:-$LOTTE_ROOT/src/chamfer_bench_oracle}
OUT_DIR=${OUT_DIR:-$LOTTE_ROOT/results/oracle_overhead}

cd "$LOTTE_ROOT"
export OMP_NUM_THREADS=1 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active
mkdir -p "$OUT_DIR"

srun --cpu-bind=none "$ORACLE_BIN" --k 10 --methods hnsw_ta --initial-list 1024 \
  --output "$OUT_DIR/k10_doubling.tsv"
# One line per query: `qid final_list_length`; column 9 is list_length.
awk 'NR>1 && $2==10 && $3=="hnsw_ta" {print $1, $9}' "$OUT_DIR/k10_doubling.tsv" \
  | sort -n -k1,1 > "$OUT_DIR/k10_oracle_l.txt"
wc -l "$OUT_DIR/k10_oracle_l.txt"
srun --cpu-bind=none "$ORACLE_BIN" --k 10 --methods hnsw_ta_oracle \
  --oracle-list-file "$OUT_DIR/k10_oracle_l.txt" \
  --output "$OUT_DIR/k10_oracle.tsv"
echo ORACLE_OVERHEAD_DONE
