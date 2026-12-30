#!/bin/bash
#SBATCH --account=def-koudas
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --time=01:00:00
#SBATCH --job-name=hnsw_ta_efsweep
#SBATCH --output=/scratch/liming76/lotte_colbert/logs/hnsw_ta_efsweep-%j.out
#
# LoTTE lifestyle HNSW-TA QPS–recall sweep with FIXED list length L.
#
# Each task passes `--initial-list L --max-list L` to `--methods hnsw_ta`:
#   * one HNSW search per query-vector per query (`searches == 1`);
#   * list depth is L for every query and does NOT double when TA does not stop;
#   * if TA does not stop inside the L rows, the arm returns the capped top-K
#     from the passages seen in the 32 lists (ta_stopped=0; recall penalized).
# This is deliberately different from the default hnsw_ta l-doubling mode
# (start 1024, double until TA stops) and from the per-query oracle run.
#
# Reference run (2026-12-23 UTC, Trillium): job 3200852. The first run with
# OMP_PLACES/OMP_PROC_BIND=spread (job 3200601) pinned all five workers to the
# same cores and was discarded as `results/lemur_region_contended/`.
# Five single-thread processes run concurrently on distinct pinned cores; this
# makes high-L QPS ~1.3x conservative (recall is unaffected). Kill the 5-way
# concurrency or the taskset pinning and the curve gets faster, not slower.
#
# Override LOTTE_ROOT / BENCH_BIN / OUT_DIR for a different checkout:
#   LOTTE_ROOT=/path/to/run sbatch run_hnsw_ta_efsweep_fixed.sbatch
# If your account/project differs, edit account and --output above.

set -eo pipefail
module load gcc/14.3

LOTTE_ROOT=${LOTTE_ROOT:-/scratch/liming76/lotte_colbert}
BENCH_BIN=${BENCH_BIN:-$LOTTE_ROOT/src/chamfer_bench_v6}
OUT_DIR=${OUT_DIR:-$LOTTE_ROOT/results/lemur_region}

cd "$LOTTE_ROOT"
export OMP_NUM_THREADS=1
mkdir -p "$OUT_DIR"

run_one() {
  local k=$1 L=$2 cpu=$3
  taskset -c "$cpu" "$BENCH_BIN" --methods hnsw_ta --k "$k" --initial-list "$L" --max-list "$L" \
    --output "$OUT_DIR/k${k}_L${L}.tsv" > "$OUT_DIR/k${k}_L${L}.log" 2>&1
}

# K=10: L = 16,32,64,128,256,512,1024. K=100: L = 64,128,256,512,1024.
tasks=("10 16" "10 32" "10 64" "10 128" "10 256" "10 512" "10 1024" \
       "100 64" "100 128" "100 256" "100 512" "100 1024")
idx=0
for t in "${tasks[@]}"; do
  while (( $(jobs -rp | wc -l) >= 5 )); do wait -n; done
  run_one $t "$idx" &
  idx=$((idx + 1))
done
wait
echo DONE
