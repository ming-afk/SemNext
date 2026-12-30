# LoTTE HNSW-TA fixed-L QPS–recall vs LEMUR-L2 — reproduction package

Reference figure: [`expected/qps_recall_lemur_vs_hnsw_ta.png`](expected/qps_recall_lemur_vs_hnsw_ta.png)
(and supplementary [`expected/qps_recall_l_strategies.png`](expected/qps_recall_l_strategies.png)).

Test date: 2026-12-24 (Trillium CPU), recorded 2026-12-25 in
[`lemur_qps_recall_report.md`](../lemur_qps_recall_report.md). The reference
sweep is Slurm job **3200852**; raw TSVs/logs are in
`var/lemur_bench/results/lemur_region/` locally and
`/scratch/liming76/lotte_colbert/results/lemur_region/` on Trillium.

## What the HNSW-TA arm is (and is not)

The blue curve is the **fixed-L** HNSW-TA arm: every point runs

```
./src/chamfer_bench_v6 --methods hnsw_ta --k K --initial-list L --max-list L
```

- `L` (= `--initial-list` = `--max-list`) is the HNSW list length (number of
  top token vectors returned per query vector list; `ef = L`).
- Each query performs **one** HNSW search per query vector at that fixed `L`
  (`searches == 1` in every TSV row; see `expected/points.tsv`).
- TA walks rows `0..L-1` of the 32 per-query-vector lists, scores each
  newly seen passage, and stops early at row `r` if the exact K-th best Chamfer
  score is `<= mean_j d_j(r)`. If it does not stop by row `L-1`, it returns the
  capped top-K among passages seen in the 32 lists and records `ta_stopped=0`
  (this is an approximate arm; no certificate fallback). **L never doubles.**
- For contrast, the default `hnsw_ta` without `--max-list` starts at `L=1024`
  and doubles until TA stops. That is the original l-doubling method; it is a
  single operating point (K=10: 99.856% recall, 82.78 ms mean, 12.1 QPS), not
  the blue curve. The per-query oracle point (65.21 ms, 15.3 QPS) is also a
  single point. Both are plotted only in `qps_recall_l_strategies.png`.

No source change to the HNSW-TA algorithm was needed for fixed L:
`emission_bench/chamfer_bench.cpp` already implements the `initial_list` /
`max_list` loop. It is the canonical source (md5
`524f723aa54534653af25a44df5c261d`) and matches Trillium
`src/chamfer_bench_v6.cpp`. This PR adds the missing scripts, the oracle
benchmark source and the Dec 25 main-file/API updates.

## Dataset, index and timing

- LoTTE `lifestyle/dev`: 268,893 passages, 40,925,212 ColBERTv2 token vectors
  (128-d), 417 queries × 32 tokens; K=10 and K=100.
- HNSW index: hnswlib L2, `M=16`, `efConstruction=200`, built over all
  40,925,212 vectors (label = vector row) with
  `/scratch/liming76/lotte_colbert/build_hnsw.py`; see
  `hnsw/hnsw_build.json` (build ~275 s, 192 threads). Index:
  `hnsw/lotte_hnsw_M16_efc200.bin` (~27 GB). Index build and data load are
  outside query timing.
- Ground truth: exact Chamfer top-1000 in
  `bench/ground_truth_passages_top1000.i32` and
  `bench/ground_truth_scores_top1000.f32`.
- QPS = `1000 / mean(total_ms)` over all 417 queries, matching the LEMUR
  convention. `total_ms` is the per-query `hnsw_ta` wall time (32 HNSW searches
  + TA scoring); 20 warmup queries per method are run first. Single thread per
  process (`OMP_NUM_THREADS=1`).
- The reference sweep ran **5 single-thread processes concurrently**, each
  pinned to a distinct core with `taskset -c <cpu>` (the script pins workers to
  CPU ids 0,1,2,...,11). High-L QPS is therefore ~1.3x conservative:
  isolated L=1024 averaged 31.8 ms vs 41.4 ms in the sweep. Recall is unaffected.
  A first run (job 3200601) with `OMP_PLACES=cores` + `OMP_PROC_BIND=spread` put
  all five processes on the same cores and was discarded
  (`results/lemur_region_contended/`); do not re-enable those variables.

### Expected HNSW-TA points (reference job 3200852; all 417 queries)

| K | L | recall@K | QPS | mean total ms | ta_stopped fraction |
|---:|---:|---:|---:|---:|---:|
| 10 | 16 | 0.631894 | 442.84 | 2.258 | 0.187 |
| 10 | 32 | 0.754916 | 277.73 | 3.601 | 0.204 |
| 10 | 64 | 0.858993 | 152.47 | 6.559 | 0.197 |
| 10 | 128 | 0.925659 | 83.54 | 11.970 | 0.187 |
| 10 | 256 | 0.960192 | 49.90 | 20.042 | 0.233 |
| 10 | 512 | 0.988729 | 40.21 | 24.872 | 0.321 |
| 10 | 1024 | 0.997842 | 21.38 | 46.764 | 0.547 |
| 100 | 64 | 0.509712 | 173.40 | 5.767 | 0.005 |
| 100 | 128 | 0.669688 | 86.49 | 11.562 | 0.005 |
| 100 | 256 | 0.814556 | 52.93 | 18.893 | 0.010 |
| 100 | 512 | 0.919736 | 36.24 | 27.593 | 0.014 |
| 100 | 1024 | 0.974700 | 22.31 | 44.822 | 0.053 |

Machine-readable values (including median/search/TA-scoring breakdown and
`mean_searches=1.000`) are in [`expected/points.tsv`](expected/points.tsv).
Recall should match exactly on the same index/ground truth; QPS is wall-clock
and will move by a few percent between runs/nodes. For K=100 and L=64 only
2/417 queries satisfy TA's stopping condition, but every query scored at least
136 passages, so a top-100 exists; it is the capped approximate point shown in
the reference figure.

## Run it on Trillium

Prerequisites in the shared workspace `/scratch/liming76/lotte_colbert`
(override with `LOTTE_ROOT`):

- `embeddings/` (ColBERTv2 document/query vectors), `hnsw/lotte_base.fbin`,
  `hnsw/lotte_queries.fbin`, `hnsw/lotte_hnsw_M16_efc200.bin`,
  `bench/passage_offsets.i64`, `bench/ground_truth_{passages,scores}_top1000.*`,
  plus the PCA/k-means files only if you run certificate arms (not needed here).
- Build the two binaries from this checkout (`hnswlib/` headers at the repo
  root are the ones used on Trillium; `-I.` makes `#include "hnswlib/hnswlib.h"`
  resolve):

```bash
module load gcc/14.3
cd /path/to/SemNext
g++ -O3 -march=native -fopenmp -std=c++17 -I. \
    emission_bench/chamfer_bench.cpp -o $LOTTE_ROOT/src/chamfer_bench_v6
g++ -O3 -march=native -fopenmp -std=c++17 -I. \
    emission_bench/chamfer_bench_oracle.cpp -o $LOTTE_ROOT/src/chamfer_bench_oracle
```

  (Verified 2026-12-30 with gcc 14.3; both compile cleanly.)

- Run the fixed-L sweep (12 tasks, ~3 min on a 192-core node; job name
  `hnsw_ta_efsweep`):

```bash
cp lemur_qps_recall_bench/run_hnsw_ta_efsweep_fixed.sbatch $LOTTE_ROOT/
sbatch $LOTTE_ROOT/run_hnsw_ta_efsweep_fixed.sbatch
```

  Outputs: `$LOTTE_ROOT/results/lemur_region/k{K}_L{L}.tsv` and `.log`
  (12 tasks: K=10 L=16..1024; K=100 L=64..1024). If your account/project is
  different, edit `#SBATCH --account` and `--output` at the top of the script.
  To re-run into another checkout: `LOTTE_ROOT=/path/to/run sbatch ...`.

- Plot the presentation figure from the rerun TSVs:

```bash
python3 lemur_qps_recall_bench/plot_qps_recall.py \
    --results-dir $LOTTE_ROOT/results/lemur_region --out-dir .
# -> ./qps_recall_lemur_vs_hnsw_ta.png (and .pdf)
```

  The script needs `pandas` + `matplotlib` and no cluster access. Compare
  `./qps_recall_lemur_vs_hnsw_ta.png` against
  `expected/qps_recall_lemur_vs_hnsw_ta.png`; plotting the reference TSVs in
  `var/lemur_bench/results/lemur_region/` regenerates that PNG pixel-for-pixel
  (verified 2026-12-30). The LEMUR-L2 points are fixed measured constants in
  `plot_qps_recall.py` (provenance below and in
  [`expected/lemur_l2_points.json`](expected/lemur_l2_points.json)); only the
  blue HNSW-TA curve is recomputed.

## What the orange LEMUR-L2 points are

Both sides use the unsquared L2 Chamfer objective
`delta(q,D) = mean_j min_{v in D} ||q_j - v||`. LEMUR was retrained with this
target (`-min L2 distance` per query token); its single-vector weights are still
retrieved by inner product in the latent space, then candidates are reranked by
exact L2 Chamfer. All LEMUR timings are single-thread, one query at a time.

- **Orange star (measured Glass HNSW pipeline point, k'=1000, ef=256)**:
  Glass HNSW over LEMUR-L2 document weights (`R=64`, `L=800`, `SQ8U`, IP).
  Candidate recall = recall after exact rerank of those candidates:
  **88.873% @10 / 78.393% @100** (`eval_glass_l2_recall.py`, reproduced in
  [`lemur_l2/expected/glass_candidates_recall.txt`](lemur_l2/expected/glass_candidates_recall.txt)).
  Single-thread pipeline: feature MLP 0.245 ms + Glass search 3.045 ms +
  L2 rerank 14.806 ms = **18.096 ms/query → 55.26 QPS** (plotted as 55 QPS).
  The 14.8 ms rerank is `6.174556 s / 417` at k'=1000
  (`lemur_l2/expected/rerank_l2_results.json`); search is
  `threads1_ef256.per_query_ms` (`lemur_l2/expected/glass_single.json`).
- **Orange dashed upper bound (rerank-only, exact-MIPS candidates)**: ignores
  candidate search and feature time (favours LEMUR) and uses exact-MIPS
  candidates (an upper bound; Glass ANN can only be worse at the same k').
  k'=1,000: 94.39% / 83.73%, 14.8 ms; k'=5,000: 98.23% / 93.92%, 73.8 ms;
  k'=50,000: 99.856% / 99.573%, ~739 ms (rerank time at 50k is a linear
  extrapolation of measured 100/1,000/5,000; candidate recall at 50k was
  measured). The plot's QPS values are `1000 / rerank_ms`:
  67.6 / 13.6 / 1.35 QPS.
- LEMUR-L2 reaches our HNSW-TA K=10 recall (~99.8%) only at ~50k candidates;
  its rerank alone then costs ~0.74 s/query, so its QPS is at most ~1.35
  versus 21.4 for HNSW-TA at L=1024. At K=100 it needs 100k–150k candidates
  (rerank alone ~1.5–2.2 s/query). Details:
  [`LEMUR_L2_BENCH.md`](LEMUR_L2_BENCH.md).

### Reproducing the LEMUR-L2 numbers (optional)

Scripts are in [`lemur_l2/`](lemur_l2/); expected JSONs and raw job logs are in
[`lemur_l2/expected/`](lemur_l2/expected/). They expect the original Trillium
layout `/scratch/liming76/lemur_lotte` (LEMUR official code already under
`lemur/`, `pyglass` wheel in `pylibs/`, venv at
`/scratch/liming76/lotte_colbert/venv`), LoTTE embeddings under
`/scratch/liming76/lotte_colbert/embeddings`, and a GPU login for training /
exact-MIPS jobs. Order of operations:

1. `python lemur_l2/make_l2_gt.py` → `l2_gt.npz` (copies the first 100 of the
   shared LoTTE exact-L2 ground truth; already exists on Trillium).
2. `sbatch train_lemur_l2.sbatch` (`run_l2/{W_cpu.pt,query_features.npy,meta.json}`;
   L2-target retrain, 100 epochs, 54.8 s on GPU).
3. Build the C++ reranker (`l2rerank.cpp`, pybind11):
   ```bash
   source /scratch/liming76/lotte_colbert/venv/bin/activate
   cd /scratch/liming76/lemur_lotte && export PYTHONPATH=$PWD/pylibs
   INC=$(python -m pybind11 --includes)
   PYBIN=$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
   SUF=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
   g++ -O3 -std=c++17 -march=native -fopenmp -fPIC -shared \
       l2rerank.cpp $INC -I$PYBIN -o l2rerank$SUF
   ```
4. `sbatch eval_mips_l2.sbatch` (exact-MIPS top-50k + candidate recalls) and
   `sbatch mips_big.sbatch` (k' up to 250k); `sbatch eval_rerank_l2.sbatch`
   (single-thread exact L2 rerank at k'=100/1,000/5,000). Together these give
   the dashed upper-bound points.
5. `sbatch eval_glass_l2.sbatch` → `run_l2/glass_candidates.npz`;
   `sbatch eval_glass_single_l2.sbatch` → `run_l2/glass_single.json`;
   `python eval_glass_l2_recall.py --cands .../glass_candidates.npz --gt .../l2_gt.npz`
   → ef256/kp1000 0.888729 / 0.783933 (the star's recall).
6. `sbatch eval_retrieval_metric_l2_cpu.sbatch` is a diagnostic that compares
   exact IP vs exact L2 single-vector retrieval on the latent weights; it found
   IP is the learned scorer (94.39% vs 0.62% recall@10 at k'=1000), which is why
   LEMUR keeps IP retrieval + L2 rerank.

Caveats: LEMUR-L2 is a retrained model (not the original MaxSim LEMUR); the
Glass graph is untuned (one R/L/quant/ef setting); LEMUR's high-k' points are
upper bounds that omit search/feature time (they favour LEMUR); the fixed-L
sweep is ~1.3x conservative for HNSW-TA because of 5-way concurrency.

## Supplementary plot: three l strategies (K=10)

`run_hnsw_ta_oracle.sbatch` runs the original l-doubling arm
(`--initial-list 1024`) and then the per-query oracle arm
(`hnsw_ta_oracle`, `--oracle-list-file` = each query's final list length from the
doubling run). Both are isolated single-thread runs; the oracle is an upper
bound on what knowing the right list length would save (doubling costs 17.6 ms /
21% more mean total latency; median barely moves because 55% of queries stop in
round 1). Outputs go to `$LOTTE_ROOT/results/oracle_overhead/`:
`k10_doubling.tsv`, `k10_oracle.tsv`, `k10_oracle_l.txt`. Then:

```bash
python3 lemur_qps_recall_bench/plot_qps_recall_l_strategies.py \
    --results-dir $LOTTE_ROOT/results/lemur_region \
    --oracle-dir $LOTTE_ROOT/results/oracle_overhead --out-dir .
# -> qps_recall_l_strategies.png
```

Without rerunning, pass `--oracle-dir expected/oracle_overhead`; the tracked
reference copies are there. Expected: doubling 82.78 ms mean / 12.1 QPS, oracle
65.21 ms / 15.3 QPS, both 99.856% recall@10; fixed-L L=1024 46.76 ms / 21.4 QPS
at 99.784% recall@10. Details: [`../hnsw_ta_oracle_report.md`](../hnsw_ta_oracle_report.md).

## Files

- `run_hnsw_ta_efsweep_fixed.sbatch` — the fixed-L sweep (the test script).
- `run_hnsw_ta_oracle.sbatch` — l-doubling vs oracle reference runs.
- `plot_qps_recall.py` — presentation figure (HNSW-TA vs LEMUR-L2).
- `plot_qps_recall_l_strategies.py` — fixed-L vs doubling vs oracle figure.
- `expected/points.tsv`, `expected/lemur_l2_points.json`,
  `expected/oracle_overhead/` — reference numbers and raw oracle TSVs.
- `expected/*.png` — reference figures (rendered from the Dec 24 TSVs).
- `LEMUR_L2_BENCH.md` — LEMUR-L2 measurement report.
- `lemur_l2/` — LEMUR-L2 training / rerank / Glass scripts and expected outputs.
- Main files touched by the same Dec 25 record:
  `emission_bench/chamfer_bench_oracle.cpp` (new; per-query oracle arm),
  `hnswlib/hnswalg.h` (optional edge-length pruning hooks + evicted-node
  memory queue), `python_bindings/bindings.cpp` (stateful query API). The
  fixed-L sweep uses the existing `emission_bench/chamfer_bench.cpp`; these
  extra main-file changes were part of the Dec 25 commit and do not alter the
  fixed-L arm's results.
