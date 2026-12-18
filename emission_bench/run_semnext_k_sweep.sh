#!/usr/bin/env bash
# Reproduce the SemNext-vs-PQ32 K sweep (K=10, 100, 1000) on LoTTE.
#
# Inputs: your embedded vectors, HNSW index, and the supporting benchmark files.
# Every path can be overridden with an environment variable; defaults follow the
# Trillium run layout under ROOT.
#
# Usage:
#   ROOT=/path/to/run ./run_semnext_k_sweep.sh
#   BASE=/path/base.fbin QUERIES=/path/queries.fbin HNSW=/path/index.bin \
#   OFFSETS=/path/passage_offsets.i64 ... ./run_semnext_k_sweep.sh
#
# Optional:
#   BENCH=/path/chamfer_bench_v6   compiled benchmark binary
#   THREADS=192                    OMP threads (default 192)
#   OUT_DIR=/path/results          output directory
#   LAUNCHER="srun --cpu-bind=none"  launch prefix (use this inside an sbatch job)
#   METHODS=flat_scan,hnsw_ta_pca128_int8_cascade_m0,hnsw_ta_pq32_m0,flat_scan
set -euo pipefail

ROOT="${ROOT:-$PWD}"
BENCH="${BENCH:-$ROOT/src/chamfer_bench_v6}"
BASE="${BASE:-$ROOT/hnsw/lotte_base.fbin}"
QUERIES="${QUERIES:-$ROOT/hnsw/lotte_queries.fbin}"
OFFSETS="${OFFSETS:-$ROOT/bench/passage_offsets.i64}"
HNSW="${HNSW:-$ROOT/hnsw/lotte_hnsw_M16_efc200.bin}"
PCA_MEAN="${PCA_MEAN:-$ROOT/bench/pca_mean.f32}"
PCA_COMPONENTS="${PCA_COMPONENTS:-$ROOT/bench/pca_components.f32}"
CENTROIDS="${CENTROIDS:-$ROOT/layout/kmeans262144_centroids.f32}"
ASSIGNMENT="${ASSIGNMENT:-$ROOT/layout/kmeans262144_assignment.i32}"
GT_PASSAGES="${GT_PASSAGES:-$ROOT/bench/ground_truth_passages_top1000.i32}"
GT_SCORES="${GT_SCORES:-$ROOT/bench/ground_truth_scores_top1000.f32}"
OUT_DIR="${OUT_DIR:-$ROOT/results}"
THREADS="${THREADS:-192}"
LAUNCHER="${LAUNCHER:-}"
METHODS="${METHODS:-flat_scan,hnsw_ta_pca128_int8_cascade_m0,hnsw_ta_pq32_m0,flat_scan}"

need_file() {
    if [[ ! -f "$1" ]]; then
        echo "missing file: $1" >&2
        echo "set the corresponding environment variable (or ROOT) and retry" >&2
        exit 1
    fi
}
need_exec() {
    if [[ ! -x "$1" ]]; then
        echo "missing executable: $1" >&2
        echo "set BENCH to the compiled chamfer_bench_v6 binary" >&2
        exit 1
    fi
}

need_exec "$BENCH"
need_file "$BASE"
need_file "$QUERIES"
need_file "$OFFSETS"
need_file "$HNSW"
need_file "$PCA_MEAN"
need_file "$PCA_COMPONENTS"
need_file "$CENTROIDS"
need_file "$ASSIGNMENT"
need_file "$GT_PASSAGES"
need_file "$GT_SCORES"

export OMP_NUM_THREADS="$THREADS"
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export OMP_WAIT_POLICY=active
mkdir -p "$OUT_DIR"

COMMON=(
    --base "$BASE"
    --queries "$QUERIES"
    --passage-offsets "$OFFSETS"
    --hnsw "$HNSW"
    --pca-mean "$PCA_MEAN"
    --pca-components "$PCA_COMPONENTS"
    --kmeans-centroids "$CENTROIDS"
    --kmeans-assignment "$ASSIGNMENT"
    --ground-truth-passages "$GT_PASSAGES"
    --ground-truth-scores "$GT_SCORES"
    --methods "$METHODS"
)

run_one() {
    local out="$1"; shift
    echo "[semnext_k_sweep] ${BENCH} ... $* --output ${out}"
    if [[ -n "$LAUNCHER" ]]; then
        # shellcheck disable=SC2086
        $LAUNCHER "$BENCH" "${COMMON[@]}" "$@" --output "$out"
    else
        "$BENCH" "${COMMON[@]}" "$@" --output "$out"
    fi
}

# Same three invocations that produced the reported Trillium v6_pq32_* files.
run_one "$OUT_DIR/v6_pq32_k10_k100_doubling.tsv" --k 10,100
run_one "$OUT_DIR/v6_pq32_k1000_doubling.tsv" --k 1000
run_one "$OUT_DIR/v6_pq32_k1000_cap8192.tsv" --k 1000 --max-list 8192

echo "[semnext_k_sweep] done. Results in: $OUT_DIR"
