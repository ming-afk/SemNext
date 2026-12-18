#!/usr/bin/env bash
# Quick 32-byte comparison: PQ32 vs PCA32, with a freshly random query subset each run.
set -euo pipefail

ROOT="${ROOT:-/scratch/liming76/lotte_colbert}"
BENCH="${BENCH:-/scratch/liming76/pqopt/chamfer_bench_pqopt}"
HELPER="${HELPER:-$(cd "$(dirname "$0")" && pwd)/make_random_query_subset.py}"
COUNT="${COUNT:-30}"
K_VALUES="${K_VALUES:-10,100,1000}"
SEED="${SEED:-}"
OUT_DIR="${OUT_DIR:-/scratch/liming76/pqopt/random_$(date +%s)}"
THREADS="${THREADS:-192}"
LAUNCHER="${LAUNCHER:-}"
METHODS="${METHODS:-hnsw_ta_pq32_m0,hnsw_ta_pq32_cluster_m0,hnsw_ta_pca32_int8_cascade_m0,hnsw_ta_pca128_int8_cascade_m0}"

mkdir -p "$OUT_DIR"
SEED_ARGS=()
if [[ -n "$SEED" ]]; then SEED_ARGS=(--seed "$SEED"); fi
python3 "$HELPER" \
  --queries "$ROOT/hnsw/lotte_queries.fbin" \
  --gt-passages "$ROOT/bench/ground_truth_passages_top1000.i32" \
  --gt-scores "$ROOT/bench/ground_truth_scores_top1000.f32" \
  --out-dir "$OUT_DIR" --count "$COUNT" "${SEED_ARGS[@]}"

export OMP_NUM_THREADS="$THREADS" OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active
ARGS=(
  --directory "$ROOT"
  --kmeans-centroids "$ROOT/layout/kmeans262144_centroids.f32"
  --kmeans-assignment "$ROOT/layout/kmeans262144_assignment.i32"
  --queries "$OUT_DIR/queries_random.fbin"
  --ground-truth-passages "$OUT_DIR/ground_truth_passages_random.i32"
  --ground-truth-scores "$OUT_DIR/ground_truth_scores_random.f32"
  --methods "$METHODS"
  --k "$K_VALUES"
  --output "$OUT_DIR/results_32b_random.tsv"
)
if [[ -n "$LAUNCHER" ]]; then
  # shellcheck disable=SC2086
  $LAUNCHER "$BENCH" "${ARGS[@]}"
else
  "$BENCH" "${ARGS[@]}"
fi
echo "[32b-random] seed: $(cat "$OUT_DIR/seed.txt")"
echo "[32b-random] done: $OUT_DIR/results_32b_random.tsv"
