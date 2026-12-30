# HNSW-TA QPS–recall sweep (vs LEMUR-L2)

Test date: 2026-12-24. LoTTE, 417 queries, single-thread per process
(`OMP_NUM_THREADS=1`), HNSW-TA with a fixed list length L (initial-list = max-list = L),
20 warmup queries. K=10 unless noted.

QPS is `1000 / mean total_ms`, matching the throughput convention used for LEMUR.

## K=10

| L | recall@10 | QPS |
|---:|---:|---:|
| 16 | 0.6319 | 442.8 |
| 32 | 0.7549 | 277.7 |
| 64 | 0.8590 | 152.5 |
| 128 | 0.9257 | 83.5 |
| 256 | 0.9602 | 49.9 |
| 512 | 0.9887 | 40.2 |
| 1024 | 0.9978 | 21.4 |

K=100:

| L | recall@100 | QPS |
|---:|---:|---:|
| 64 | 0.5097 | 173.4 |
| 128 | 0.6697 | 86.5 |
| 256 | 0.8146 | 52.9 |
| 512 | 0.9197 | 36.2 |
| 1024 | 0.9747 | 22.3 |

## LEMUR-L2 comparison

- LEMUR-L2 actual Glass HNSW at k'=1000, ef=256: recall 88.87%, single-thread
  pipeline 18.1 ms/query = **55 QPS**.
- At the same ~89% recall, the HNSW-TA curve interpolates to roughly **~115–120 QPS**
  (between L=64 at 86% / 152 QPS and L=128 at 93% / 83.5 QPS). HNSW-TA is about 2× faster.
- At ~99.8% recall, HNSW-TA gives **21.4 QPS** (L=1024). LEMUR-L2 needs ~50k candidates
  to reach 99.856%; rerank alone is ~0.74 s/query (~1.35 QPS), so HNSW-TA is ~15× faster
  there.
- The LEMUR MaxSim point (11.8 ms, 85 QPS, 91.2% MaxSim recall) is not directly comparable:
  its objective is MaxSim, while HNSW-TA is Chamfer.

## Caveat

The sweep ran 5 single-thread processes concurrently on distinct pinned cores. High-L
timings are therefore somewhat conservative: for the same 228 one-round queries, the
isolated baseline averaged 31.8 ms at L=1024, while this sweep averaged 41.4 ms
(~1.3× slower). The relative comparison above is still conservative for HNSW-TA.

Reproduction (scripts, fixed-L note, build commands, expected points and reference
figure): [`lemur_qps_recall_bench/README.md`](lemur_qps_recall_bench/README.md).
Reference outputs: `lemur_qps_recall_bench/expected/`; local raw TSVs:
`var/lemur_bench/results/lemur_region/`; remote:
`/scratch/liming76/lotte_colbert/results/lemur_region/`. The first run with invalid
pinning is kept remotely as `results/lemur_region_contended/`.
