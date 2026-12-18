#!/usr/bin/env bash
# Quick equal-code-size comparison: PQ32 vs PQ128 vs PCA-int8 cascade on ColBERTv2.
# PQ32:  32 code bytes + 4 error bytes per vector.
# PQ128: 128 code bytes + 4 error bytes per vector (same code bytes as PCA-int8).
# PCA-int8 cascade: 128 code bytes per vector (+ bound metadata).
# Runs only a small number of queries by default.
set -euo pipefail

ROOT="${ROOT:-/scratch/liming76/lotte_colbert}"
V6="${V6:-$ROOT/src/chamfer_bench_v6}"
PQ128="${PQ128:-$ROOT/src/chamfer_bench_pq128}"
OUT_DIR="${OUT_DIR:-$ROOT/results_equal_memory}"
QUERIES_LIMIT="${QUERIES_LIMIT:-30}"
K_VALUES="${K_VALUES:-10,100,1000}"
THREADS="${THREADS:-192}"
LAUNCHER="${LAUNCHER:-}"

need_exec() { [[ -x "$1" ]] || { echo "missing executable: $1" >&2; exit 1; }; }
need_exec "$V6"
need_exec "$PQ128"
mkdir -p "$OUT_DIR"

export OMP_NUM_THREADS="$THREADS" OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active
COMMON=(
    --directory "$ROOT"
    --kmeans-centroids "$ROOT/layout/kmeans262144_centroids.f32"
    --kmeans-assignment "$ROOT/layout/kmeans262144_assignment.i32"
    --k "$K_VALUES"
    --queries-limit "$QUERIES_LIMIT"
)

run_one() {
    local bin="$1" methods="$2" out="$3"
    echo "[equal-memory] $bin --methods $methods -> $out"
    if [[ -n "$LAUNCHER" ]]; then
        # shellcheck disable=SC2086
        $LAUNCHER "$bin" "${COMMON[@]}" --methods "$methods" --output "$out"
    else
        "$bin" "${COMMON[@]}" --methods "$methods" --output "$out"
    fi
}

# Baseline PQ32 + PCA-int8 (from the canonical v6 binary).
run_one "$V6" "hnsw_ta_pq32_m0,hnsw_ta_pca128_int8_cascade_m0" \
    "$OUT_DIR/equalmem_pq32_pca_k${K_VALUES//,/_}.tsv"

# PQ128 (same 128 B code size as PCA-int8) + PCA-int8.
run_one "$PQ128" "hnsw_ta_pq128_m0,hnsw_ta_pca128_int8_cascade_m0" \
    "$OUT_DIR/equalmem_pq128_pca_k${K_VALUES//,/_}.tsv"

echo "[equal-memory] done. Results: $OUT_DIR"
echo "Note: code bytes/vector: PQ32=32+4, PQ128=128+4, PCA-int8=128 (+ 32 beyond + 32 error + ring/lane metadata)."
