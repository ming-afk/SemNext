# LEMUR-L2 vs our HNSW-TA, single-thread, L2 objective

Both sides use the project's L2 Chamfer objective:
`delta(q,D) = mean_j min_{v in D} ||q_j - v||` (unsquared L2, smaller is better).
LEMUR was retrained with this target (`-min L2 distance` per query token); its single-vector
weights are still retrieved by inner product in the latent space, then candidates are reranked
by exact L2 Chamfer. All query timings are one thread.

This is **single-thread only** and is not resource-matched at 8/16/32 cores. The scripts, raw
reference artifacts and the exact commands are in
[README.md](README.md); the presentation figure is
[expected/qps_recall_lemur_vs_hnsw_ta.png](expected/qps_recall_lemur_vs_hnsw_ta.png).

## Our fixed point (not swept)

- HNSW-TA (M=16, l=1024 doubling, effort 1), single thread, all 417 queries:
  - K=10: recall 99.856%, 44.7 ms/query (22.4 QPS)
  - K=100: recall 99.945%, 237.3 ms/query (4.21 QPS)
- HNSW-TA + PQ32 exact check, single thread: K=10 2,790 ms (0.36 QPS), K=100 4,040 ms
  (0.25 QPS), recall 1.0.

## LEMUR-L2 sweep

Candidate recall is shown with **exact-MIPS candidate selection** (an upper bound: Glass ANN can
only be worse at the same k'). L2 rerank timings are measured single-thread; values at k' > 5,000
are linear extrapolations of the measured 100/1,000/5,000 points.

| candidates k' | recall@10 | recall@100 | L2 rerank ms/query |
|---:|---:|---:|---:|
| 1,000 | 94.39% | 83.73% | 14.8 |
| 5,000 | 98.23% | 93.92% | 73.8 |
| 50,000 | 99.856% | 99.573% | ~739 |
| 100,000 | 99.928% | 99.878% | ~1,476 |
| 150,000 | 99.976% | 99.969% | ~2,215 |
| 250,000 | 100% | 100% | ~3,702 |

Actual Glass HNSW candidates at k'=1,000, ef=256: recall 88.87% / 78.39%; single-thread pipeline
(feature + search + rerank) = 18.1 ms/query, ~55 QPS. Feature extraction alone is ~0.25 ms/query.

## Conclusion

- LEMUR-L2 reaches our HNSW-TA K=10 recall only at roughly 50,000 candidates; its rerank alone
  then costs ~0.74 s/query, so its QPS is at most ~1.3 versus our 22.4.
- It reaches our K=100 recall only between 100,000 and 150,000 candidates; at 100,000 its rerank
  alone already costs ~1.48 s/query (~0.68 QPS), versus our 4.21 QPS at higher recall.
- At 250,000 candidates it reaches 100% recall, but that is essentially exhaustive reranking
  (~3.7 s/query), no better than our exact PQ32 point.
- Therefore LEMUR never enters the same QPS–recall frontier as our HNSW point; it can only match
  our recall with near-exhaustive candidate sets, far below our QPS.
