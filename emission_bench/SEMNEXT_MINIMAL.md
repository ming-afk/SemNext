# SemNext exact-search extract

`semnext_minimal.cpp` is a readable slice of `chamfer_bench.cpp` containing only what differs between the two exact-search arms:

| arm | `certificate_kind` | certificate pass |
|---|---|---|
| `hnsw_ta_pq32_m0` (PQ32 baseline) | 3 | `pq32_certificate_pass` |
| `hnsw_ta_pca128_int8_cascade_m0` (SemNext) | 2 | `int8_certificate_pass` |

The source used for the Trillium `v6_pq32_*` results is byte-identical to `emission_bench/chamfer_bench.cpp` (md5 `524f723aa54534653af25a44df5c261d`).

## What is kept

1. **Shared step 1 — HNSW lists + threshold algorithm** (`ChamferSearcher::hnsw_ta`, extract lines ~309+):
   - expands HNSW lists until the TA stops,
   - scores passages and maintains the top-K heap,
   - records the stop-row radii `t_j` (one per query vector) used by step 2.
2. **Step 2 — the only difference**:
   - `pq32_certificate_pass` (extract ~590+): for each base vector, compute the PQ32 lower bound `| ||q_j - v^|| - e_v |`; if `< t_j`, do the exact 128-d distance (survivors are counted as exact work).
   - `int8_certificate_pass` (extract ~438+): optionally skip whole k-means clusters with the ring bound, then test int8 PCA prefixes level by level; only lanes surviving all bounds reach an exact distance.
3. **Work accounting** (`WorkUnits`, `QueryResult`, extract ~252+): both arms count the same unit, one 128-d distance. The reported fraction is
   `result.work.total() / (kQueryVectors * n)` (canonical source line 1459).

Both arms therefore share the same step-1 work and the same scoring kernel; the measured `work_fraction` difference is exactly the difference in the two certificate passes.

## Useful detail for the coworkers

- PQ32 always pays a fixed bound-pass cost over all vectors:
  `work.level[0] = 32 * n * (32 + 2) / 128` — this is the 26.56% linear-scan-equivalent floor that appears in every PQ32 row.
- The SemNext int8 cascade has no full-vector fixed pass. It pays `clusters * 32` cluster bounds, then only level/block work for the clusters that survive the ring bound. That is why its measured work fraction is lower.

Trillium `v6` medians (same LoTTE lifestyle/dev data, 417 queries, recall 1.0):

| K | PQ32 | SemNext int8 cascade | reduction |
|---|---|---|---|
| 10 | 31.70% | 24.47% | 22.8% |
| 100 | 43.66% | 40.57% | 7.1% |
| 1000 (doubling) | 76.20% | 67.26% | 11.7% |
| 1000 (cap8192) | 84.63% | 73.38% | 13.3% |

## What was removed

Data loading, HNSW/PQ32/int8 index construction, `flat_scan`, the PCA64 arm (`certificate_pass`), and the timing/TSV harness. The search code for `certificate_kind == 2` and `3` is copied verbatim. The one executable edit is removing the `certificate_kind == 1` branch from the dispatch in `hnsw_ta` (never taken by these two arms; marked `OMITTED ARM` in the extract). This file is not a standalone binary; run the canonical `chamfer_bench.cpp` (or the Trillium binary) for experiments.

## Reproduce the K sweep with your own files

Given your base/query embeddings (`--base`, `--queries`), HNSW index (`--hnsw`), and the supporting benchmark files, run:

```bash
cd emission_bench
ROOT=/path/to/your/run \
BASE=/path/to/base.fbin \
QUERIES=/path/to/queries.fbin \
HNSW=/path/to/index.bin \
OFFSETS=/path/to/passage_offsets.i64 \
PCA_MEAN=/path/to/pca_mean.f32 \
PCA_COMPONENTS=/path/to/pca_components.f32 \
CENTROIDS=/path/to/kmeans262144_centroids.f32 \
ASSIGNMENT=/path/to/kmeans262144_assignment.i32 \
GT_PASSAGES=/path/to/ground_truth_passages_top1000.i32 \
GT_SCORES=/path/to/ground_truth_scores_top1000.f32 \
./run_semnext_k_sweep.sh
```

If your files follow the Trillium layout, setting `ROOT` is enough. `BENCH` points to the compiled `chamfer_bench_v6` binary.

The script runs the same three invocations as the reported results:

- `--k 10,100` -> `v6_pq32_k10_k100_doubling.tsv`
- `--k 1000` -> `v6_pq32_k1000_doubling.tsv`
- `--k 1000 --max-list 8192` -> `v6_pq32_k1000_cap8192.tsv`

For a Slurm job, use the provided `run_semnext_k_sweep.sbatch` (set `ROOT` to your run directory and adjust the account/partition).
