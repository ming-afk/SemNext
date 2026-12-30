# HNSW-TA: doubling vs per-query oracle list length

Test date: 2026-12-24. **Single-threaded** on the Trillium CPU partition (1 CPU,
`OMP_NUM_THREADS=1`).

## Setup

- LoTTE: 268,893 passages, 40,925,212 vectors, 417 queries, K=10.
- `chamfer_bench_oracle`, full LoTTE, same HNSW index, same ground truth, 20
  warmup queries per method.
- `doubling`: list length starts at 1,024 and doubles until TA stops (the
  current method).
- `oracle`: for each query, use the final list length from the doubling run as
  a per-query known value; build the HNSW list once at that length.
- The oracle run used exactly one search per query; its list lengths, stop
  rows, and recall were identical to the doubling run.

## Results (ms/query)

| set | method | total mean | total median | HNSW search mean | TA scoring mean |
|---|---|---:|---:|---:|---:|
| all 417 | doubling | 82.78 | 43.74 | 52.38 | 30.40 |
| all 417 | oracle | **65.21** | 44.04 | **35.52** | 29.68 |
| change | | **−17.57 (−21.2%)** | +0.30 | **−16.86 (−32.2%)** | −0.71 |

The median does not improve because **228 of 417 queries (54.7%) stop in the
first round** (l=1,024) and therefore never double. Among the 189 queries that
double at least once:

| set | doubling total | oracle total | change | doubling search | oracle search | change |
|---|---:|---:|---:|---:|---:|---:|
| 189 multi-round queries | 144.30 | 105.24 | **−39.07 (−27.1%)** | 92.99 | 55.48 | **−37.51 (−40.3%)** |

Overhead by number of doubling rounds:

| rounds | queries | mean total overhead | % of doubling total |
|---:|---:|---:|---:|
| 1 | 228 | −0.2 ms | −0.8% (noise) |
| 2 | 113 | 18.7 ms | 20.6% |
| 3 | 65 | 57.5 ms | 29.5% |
| 4 | 10 | 126.4 ms | 34.1% |
| 5 | 1 | 269.2 ms | 40.5% |

## Work and correctness

- HNSW distance computations (mean): 433,775 → 283,098 (**−34.7%**).
- Total work (mean % of a linear scan): 1.92% → 1.89% — only a small change,
  because TA document scoring dominates the work metric.
- Recall vs ground truth: 0.99856 for both; list lengths and stop rows
  identical.

## Takeaway

Not knowing the stopping point costs about **17.6 ms per query on average
(21% of single-thread total latency)**; the HNSW search itself costs 32% more
on average. The cost is concentrated in the multi-round queries: 27% mean total
latency and 40% HNSW search time. The median is unchanged because most queries
stop in the first round. An oracle per query is unrealistic, so this is an
upper bound on the savings; a practical scheme would need to predict a good
single list length.

Reproduction: [`lemur_qps_recall_bench/run_hnsw_ta_oracle.sbatch`](lemur_qps_recall_bench/run_hnsw_ta_oracle.sbatch)
and [`lemur_qps_recall_bench/README.md`](lemur_qps_recall_bench/README.md); C++ source:
`emission_bench/chamfer_bench_oracle.cpp`. Raw TSVs/oracle list/job log:
`var/hnsw_ta_oracle/` locally, with a tracked reference copy in
`lemur_qps_recall_bench/expected/oracle_overhead/`.
