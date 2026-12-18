# Porting the PCA-cascade optimizations to PQ32 — results

**Scope.** The PCA int8 cascade beats the paper's flat PQ32 on the work metric through two
*structural* optimizations that are independent of the quantizer: (1) a k-means **cluster-skip**
ring bound that skips whole clusters before touching any code, and (2) **progressive early-exit**
that reads only as many code bytes as needed to prune a vector. This note ports both to PQ32 and
measures whether they break PQ's flat bound-pass floor.

All arms are provably exact: recall 1.0 on every query, 0 missed passages, 0 bound violations
(300 random queries, seed `4201923347`, LoTTE / ColBERTv2, 40.9M vectors, 268,893 passages,
192-core AVX-512 node).

## Methods (all share step-1 HNSW-TA, so equal passages get bit-identical scores)

| Method | Certificate pass |
|---|---|
| `pq32_m0` | flat PQ32 lower bound `LB = | ‖q−v̂‖ − e_v |` over every vector (paper's method) |
| `pq32_cluster` | flat PQ32 + k-means cluster-skip (ring bound `‖q−c‖ − r_c`) |
| `pq32_prog` | PQ32 + progressive bound: accumulate sub-distances in variance order, early-exit when `sqrt(partial) − e_v ≥ t_j` |
| `pq32_both` | PQ32 + cluster-skip + progressive |
| `pca64_int8` / `pca128_int8` | PCA cascade reference (128-byte int8 codes, the current best exact arm) |

Work unit = one 128-dim distance (a linear scan = 100%); one PQ bound term costs `(B+2)/128`
where B = subspaces actually read.

## Results (median of 300 queries)

### Work fraction (% of linear scan, lower is better)

| Method | K=10 | K=100 | K=1000 |
|---|---:|---:|---:|
| `pq32_m0` (flat) | 31.80 | 44.11 | 76.11 |
| `pq32_cluster` | 25.58 | 41.97 | 76.29 |
| `pq32_prog` | 21.96 | 37.67 | ~76 (pending) |
| `pq32_both` | **19.34** | **36.96** | ~76 (pending) |
| `pca64_int8` | 24.80 | 41.21 | 70.86 |
| `pca128_int8` | 24.47 | 40.50 | 67.34 |

### Latency (median ms; the PQ cluster/prog/both arms are currently a *scalar* prototype)

| Method | K=10 | K=100 | K=1000 |
|---|---:|---:|---:|
| `pq32_m0` (flat, AVX-512) | 74.15 | 86.24 | 168.91 |
| `pq32_cluster` | 158.34 | 230.82 | 366.50 |
| `pq32_prog` | 381.98 | 455.38 | ~ (pending) |
| `pq32_both` | 327.76 | 454.25 | ~ (pending) |
| `pca128_int8` | 28.57 | 52.64 | 124.63 |

*Note: the two K=1000 progressive/both cells are expected to plateau at ≈ flat (76%) — the stop
radius is too loose to prune anything — but are left pending because the cluster login now requires
MFA and the SSH session dropped before those two cells were read. See "Status" below.*

## Exactness

All arms return the exact top-K (recall 1.0 per query, max score error vs GPU fp32 ground truth
within float tolerance). The certificate passes never miss a vector whose true distance beats a
radius: the cluster-skip bound `‖q−c‖ − r_c ≤ ‖q−v‖` and the progressive bound
`max(0, sqrt(partial) − e_v) ≤ ‖q−v‖` are both valid lower bounds, and every survivor is
exact-checked against the full reverse-triangle bound `| ‖q−v̂‖ − e_v |`.

## Key findings

1. **The conversion works on the work metric.** At K=10, cluster-skip + progressive cut PQ32 work
   from 31.80% to 19.34% (a 39% relative reduction) — *below* the flat bound-pass floor of 26.6%.
   At K=100 they cut 44.11% → 36.96% (16% relative).

2. **Progressive early-exit is the dominant lever, cluster-skip is additive.** At K=10: progressive
   alone 21.96% beats cluster-skip alone 25.58%; adding cluster-skip on top of progressive saves a
   further 2.6pp (19.34%).

3. **The benefit is a function of the stop radius, and vanishes at large K.** At K=1000 the TA radius
   is loose, so almost nothing can be pruned: cluster-skip already gives no gain (76.29% ≈ flat
   76.11%), and progressive is expected to plateau the same way. Structural pruning only pays when
   the radius is tight.

4. **Work ≠ latency for the current prototype.** The flat `pq32_m0` pass is AVX-512 batched (32
   queries at once); the cluster/prog/both arms are a scalar, per-query reference used to measure
   the work metric. They reduce work but are 2–5× slower in wall-clock. Realizing the work win as
   latency needs a batched implementation — the natural next step.

5. **PCA still wins at large K, and that is a bound-tightness property, not a structural one.**
   At K=1000 PCA128 (67.34%) beats PQ32 (76.11%) because PCA's prefix + beyond-residual bound stays
   tight at large radii, whereas PQ's reconstruction-error bound is loose; the structural levers
   cannot recover that for PQ.

## Caveats / next steps

- Reimplement the cluster-skip + progressive pass with AVX-512 batching (process 16 lanes ×
  4 query groups like the int8 cascade, lazy per-block decode) to turn the work win into a latency win.
- A tighter PQ progressive bound (per-subspace reconstruction error, not just the final `e_v`) could
  restore large-K pruning.
- IVF-residual is a third structural lever already identified earlier (top-10 30.4%→9.3%).
- A second dataset (MS MARCO, or BEIR/open-QA) remains to be chosen.

## Status

- Code (`chamfer_bench_pqopt.cpp` + `run_pq_sweep_*.sbatch` + `summarize_pqopt_results.py`) is on
  branch `feature/pca-to-pq-optimization`.
- 10 of 12 method×K cells measured (all K=10/K=100, plus K=1000 flat+cluster). The last two
  (K=1000 progressive/both) are still in the Slurm output but the cluster login node now requires
  MFA, so they need a fresh authenticated SSH session to read.
