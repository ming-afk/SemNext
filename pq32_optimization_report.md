# Porting the PCA-cascade optimizations to PQ32 — results

**Scope.** The PCA int8 cascade beats the paper's flat PQ32 on the work metric through two
*structural* optimizations that are independent of the quantizer: (1) a k-means **cluster-skip**
ring bound that skips whole clusters before touching any code, and (2) **progressive early-exit**
that reads only as many code bytes as needed to prune a vector. This note ports both to PQ32 and
measures whether they break PQ's flat bound-pass floor.

All arms are provably exact: the bounds are lower bounds by construction, and the measured runs
returned the exact top-K on every query (recall 1.00000 on all 3,600 method×query×K rows, max
score error ≤ 2.4e-7 vs the fp32 ground truth, no query with a missed top-K passage). Data: 300
random queries, seed `4201923347`, LoTTE / ColBERTv2, 40.9M vectors, 268,893 passages, 192-core
AVX-512 node.

## Methods (all share step-1 HNSW-TA, so equal passages get bit-identical scores)

| Method | Certificate pass |
|---|---|
| `pq32_m0` | flat PQ32 lower bound `LB = | ‖q−v̂‖ − e_v |` over every vector (paper's method) |
| `pq32_cluster` | flat PQ32 + k-means cluster-skip (ring bound `‖q−c‖ − r_c`) |
| `pq32_prog` | PQ32 + progressive bound: accumulate sub-distances in variance order, early-exit when `sqrt(partial) − e_v ≥ t_j` |
| `pq32_both` | PQ32 + cluster-skip + progressive |
| `pca64_int8` / `pca128_int8` | PCA cascade reference: int8 codes of the first 64/128 PCA coordinates (the current index stores all 128 dims; see "Memory accounting") |

Work unit = one 128-dim distance (a linear scan = 100%); one PQ bound term costs `(B+2)/128`
where B = subspaces actually read.

## Results (median of 300 queries)

### Work fraction (% of linear scan, lower is better)

| Method | K=10 | K=100 | K=1000 |
|---|---:|---:|---:|
| `pq32_m0` (flat) | 31.80 | 44.11 | 76.11 |
| `pq32_cluster` | 25.58 | 41.97 | 76.29 |
| `pq32_prog` | 21.96 | 37.67 | 73.02 |
| `pq32_both` | **19.34** | **36.96** | 73.05 |
| `pca64_int8` | 24.80 | 41.21 | 70.86 |
| `pca128_int8` | 24.47 | 40.50 | 67.34 |

### Latency (median ms; the PQ cluster/prog/both arms are currently a *scalar* prototype)

| Method | K=10 | K=100 | K=1000 |
|---|---:|---:|---:|
| `pq32_m0` (flat, AVX-512) | 74.15 | 86.24 | 168.91 |
| `pq32_cluster` | 158.34 | 230.82 | 366.50 |
| `pq32_prog` | 381.98 | 455.38 | 557.61 |
| `pq32_both` | 327.76 | 454.25 | 599.70 |
| `pca128_int8` | 28.57 | 52.64 | 124.63 |

## Exactness

All arms return the exact top-K (recall 1.00000 on every query, max score error vs GPU fp32 ground
truth ≤ 2.4e-7). The certificate passes never miss a vector whose true distance beats a radius:
the cluster-skip bound `‖q−c‖ − r_c ≤ ‖q−v‖` and the progressive bound
`max(0, sqrt(partial) − e_v) ≤ ‖q−v‖` are both valid lower bounds, and every survivor is
exact-checked against the full reverse-triangle bound `| ‖q−v̂‖ − e_v |`. These are proofs and
matched results; this run's TSV does not include a per-vector violation counter.

## Memory accounting (was the 32-byte comparison fair?)

The "32 bytes" used in the comparison is the code payload read by the bound pass, **not** the
total memory footprint. Per vector, excluding the shared HNSW index and the cluster tables
discussed below:

| per-vector storage | PQ32 | PCA32-int8 | PCA64-int8 | PCA128-int8 |
|---|---:|---:|---:|---:|
| codes stored | 32 B (+4 B `e_v`) | 128 B | 128 B | 128 B |
| bound metadata stored | — (`e_v`) | 64 B (8 levels × beyond+error) | 64 B | 64 B |
| ring/lane metadata | — | 12 B | 12 B | 12 B |
| **total stored** | **36 B** | **204 B** | **204 B** | **204 B** |
| code prefix read by the bound pass | 32 B | 32 B | 64 B | 128 B |

- **PQ's 256 codewords per subspace are not the issue.** The PQ32 codebook is
  `32 × 256 × 4 × 4 B = 128 KiB`, about 0.01% of the 1.47 GB PQ32 code+error array at 40.9M
  vectors. PCA's basis is a comparable 128 KiB. Fixed tables cannot explain the gap.
- **The real gap is PCA's full-depth index and metadata.** The current `Int8CertificateIndex`
  stores all 8 levels (128 dims of int8 codes, 8 beyond + 8 error floats, ring/lane metadata)
  even when the method reads only a 32- or 64-dim prefix. So PCA32 is ~204 B/vector, about 5.7×
  PQ32's 36 B/vector. PCA32 vs PQ32 is an *equal code-prefix* comparison, not an equal-memory
  one; PCA64/PCA128 vs PQ32 are not equal-memory either.
- **The cluster arms are not memory-neutral.** `pq32_cluster`/`pq32_both` reuse the PCA int8
  index for cluster layout and mapping, so they currently pay PQ32 + the full PCA index. A
  standalone PQ cluster implementation would need the 262,144 × 128 fp32 centroids (~128 MiB)
  and radii/offsets (~3 MiB): ~9% over flat PQ32's 1.47 GB code+error array. Reordered PQ codes
  also need a per-vector slot→row map (~4 B/vector, ~164 MB, ~11%), making the realistic
  cluster-skip overhead ~20%. Progressive early-exit needs no extra per-vector memory. The flat
  baseline does not pay the cluster overhead, so the cluster-skip work gain has a memory price
  that should be reported.
- **The 4-bit arm was not a packed 32-byte test.** `build_int8_certificate_index(..., 4)` only
  clips the quantized values to [-7, 7]; it still stores one `int8_t` per coordinate. The
  `pca64_int4` run therefore read 64 B of code (not 32 B) and stored 204 B/vector. Its poor
  result says coarser 4-bit values at a 64-dim prefix did not help; it does not establish that a
  packed 4-bit (32 B) code fails. A genuine equal-memory 4-bit test still needs packed codes and a
  matching decode path.

## Paper NDC vs this work metric

The paper evaluates NDC (query-to-vector distance computations), not latency. Under the strict
reading of that metric, our two structural optimizations are mostly invisible:

| NDC (% of linear scan) | K=10 | K=100 | K=1000 |
|---|---:|---:|---:|
| `pq32_m0` | 5.197 | 17.536 | 49.483 |
| `pq32_cluster` | 5.196 | 17.532 | 49.474 |
| `pq32_prog` | 5.197 | 17.536 | 49.483 |
| `pq32_both` | 5.196 | 17.532 | 49.474 |

Here NDC counts only full query-to-vector distances: HNSW graph distances + TA passage scoring +
the exact checks of certificate survivors. It does not count the PQ compressed-code bound pass
(the cost the work metric exists to expose) or k-means centroid distances (the cluster arms would
add 0.64% of a linear scan if counted).

- **Progressive early-exit changes NDC by exactly zero.** It returns the same survivors and only
  stops reading subspaces earlier.
- **Cluster-skip changes NDC by ~0.02% relative**, because it avoids a small number of
  false-positive exact survivor checks. At K=10 the work reduction 31.80% → 19.34% becomes
  5.1970% → 5.1956% NDC.
- **Bound tightness is what moves NDC.** At the same 32-byte code prefix, PCA32 has *higher* NDC
  than PQ32 (10.77% vs 5.20% at K=10, 30.39% vs 17.54% at K=100, 60.41% vs 49.48% at K=1000)
  because its tail bound is looser. PCA64/PCA128 lower NDC (2.89%/1.87% at K=10) but store
  ~204 B/vector vs PQ32's 36 B/vector.
- **If NDC is meant to count compressed-code bounds too, the charging rule must be stated.** Does
  one (query vector, vector) bound count as one distance? Do partial progressive reads count
  fractionally? An unweighted per-pair count still hides progressive early-exit.

Recommendation: if the paper reports NDC only, report NDC and the byte-weighted work metric side
by side, and do not claim the cluster/progressive conversion as an NDC win. The NDC lever is a
tighter bound (larger PCA prefix, IVF residual, per-subspace reconstruction error), which is the
opposite trade-off from the fixed-pass structural savings measured here.

## Key findings

1. **The conversion works on the work metric.** At K=10, cluster-skip + progressive cut PQ32 work
   from 31.80% to 19.34% (a 39% relative reduction) — *below* the flat bound-pass floor of 26.6%.
   At K=100 they cut 44.11% → 36.96% (16% relative).

2. **Progressive early-exit is the dominant lever, cluster-skip is additive.** At K=10: progressive
   alone 21.96% beats cluster-skip alone 25.58%; adding cluster-skip on top of progressive saves a
   further 2.6pp (19.34%).

3. **The benefit is a function of the stop radius and largely vanishes at large K.** At K=1000 the
   TA radius is loose: cluster-skip alone gives no gain (76.29% ≈ flat 76.11%) and progressive plus
   cluster-skip only reaches 73.02%/73.05% (vs 76.11%). Structural pruning pays most when the
   radius is tight.

4. **Work ≠ latency for the current prototype.** The flat `pq32_m0` pass is AVX-512 batched (32
   queries at once); the cluster/prog/both arms are a scalar, per-query reference used to measure
   the work metric. They reduce work but are 2–5× slower in wall-clock. Realizing the work win as
   latency needs a batched implementation — the natural next step.

5. **PCA still wins at large K, and that is a bound-tightness property, not a structural one.**
   At K=1000 PCA128 (67.34%) beats PQ32 (76.11%) because PCA's prefix + beyond-residual bound stays
   tight at large radii, whereas PQ's reconstruction-error bound is loose; the structural levers
   cannot recover that for PQ. Note the memory asymmetry: that PCA128 arm stores ~204 B/vector vs
   PQ32's 36 B/vector.

## Caveats / next steps

- Reimplement the cluster-skip + progressive pass with AVX-512 batching (process 16 lanes ×
  4 query groups like the int8 cascade, lazy per-block decode) to turn the work win into a latency win.
- Make the byte-budget comparison truly equal-memory: store only the PCA prefix levels a method
  uses, pack the 4-bit codes, and count bound metadata, centroid tables and lane metadata. The
  current 32-byte label is equal code-prefix bytes, not equal allocated bytes.
- A tighter PQ progressive bound (per-subspace reconstruction error, not just the final `e_v`) could
  restore large-K pruning.
- IVF-residual is a third structural lever already identified earlier (top-10 30.4%→9.3%).
- A second dataset (MS MARCO, or BEIR/open-QA) remains to be chosen.

## Status

- Code (`chamfer_bench_pqopt.cpp` + `run_pq_sweep_*.sbatch` + `summarize_pqopt_results.py`) is on
  branch `feature/pca-to-pq-optimization` and pushed to `origin`.
- All 12 method×K cells are measured (Slurm job `3153831`, `pq_sweep300_3153831.tsv`; 3,600 rows).
  The K=1000 progressive/both cells were recovered from the job output on 2026-12-19 and are now
  in the tables above.
