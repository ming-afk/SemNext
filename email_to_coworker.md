# Draft email — aligning with the teammate who evaluates all algorithms

Subject: Exact Chamfer search — our findings + aligning on experiment settings

Hi [Name],

I've been benchmarking provably-exact Chamfer (ColBERT late-interaction) top-K search
against the paper's PQ32 baseline, and I'd like to share the headline results and align
with your evaluation before we lock in any numbers for the paper.

**What we found (all methods exact: recall 1.0 on every query, 0 missed top-K vectors; the
bounds are lower bounds by construction):**

1. The int8 PCA cascade is a genuine exact method, not "HNSW plus luck." HNSW only proposes
   candidates and a stop radius; exactness comes from a lower-bound certificate pass that
   covers every vector. With a 128-byte code prefix it beats PQ32 in total work at every K
   (~24.5% vs 31.8% at K=10; 40.5% vs 44.1% at K=100; 67.3% vs 76.1% at K=1000, median
   work fraction on a linear scan). Caveat: this is equal *code bytes*, not equal memory; the
   current PCA index also stores per-level bound metadata and lane metadata (~204 B/vector),
   whereas PQ32 stores 32 B codes + 4 B error.

2. The win is the access pattern, not the quantizer. PCA's cluster-skip + prefix early-exit
   avoids the fixed full-corpus code pass that PQ always pays: PQ32 has a hard 26.6% floor,
   and PQ128's flat bound pass alone exceeds 100% of a linear scan. This is a property of
   the work metric (it counts bound evaluation), so it should be stated explicitly rather
   than read as "PCA quantizes better."

3. At an equal 32-byte code prefix, PCA32 only ties/wins at K=10 and loses at K>=100. The first
   32 PCA dimensions capture ~52% of variance, so the tail bound is loose; as K grows the
   survivor count blows up. I'm currently sweeping prefix depth (16..128 dims) and testing a
   4-bit codec to close that gap at fixed bytes — this is the one place where PQ still wins
   fairly.

4. The m-rank certificate formulation (provable rank error) is exact but not competitive at
   32 bytes (it exact-scores nearly every passage), and m=20 is indistinguishable from m=0 in
   this geometry. Worth mentioning only as a guarantee, not as a headline.

**To make our numbers directly comparable to yours, can we align on:**

- Work metric / NDC: if NDC counts only exact query-to-vector distances, our cluster-skip and
  progressive gains are nearly invisible (they reduce the compressed-code pass; NDC moves only
  ~0.02%); if NDC counts compressed-code bound evaluations, how is a partial progressive bound
  charged? We can report both NDC and byte-weighted work (unit: one 128-d distance; a PQ code =
  (B+2)/128).
- Byte budget: equal bytes vs. equal memory, and whether to also report wall-clock latency —
  our arms rank differently on work vs. latency (the no-HNSW variant is fastest but does 2.4x
  more work). For memory, PQ's 256-codeword-per-subspace codebook is only ~128 KiB for PQ32
  (negligible at 40.9M vectors), but PCA's per-level bound metadata and any k-means centroids
  do need to be counted too.
- Query set / K / seed, and the exactness protocol (recall 1.0 per query, 0 missed, 0 bound
  violations, float slack EPS).
- Hardware and threads (Trillium 192-core AVX-512), and whether step-1 HNSW is shared across
  all arms for a fair certificate comparison.

**Proposals for the paper:**

- Add the int8 PCA cascade as a second exact-search arm next to PQ32, with both equal-bytes
  and equal-memory columns.
- Include the prefix-depth ablation so the mechanism (tail variance) is visible, not just one
  number.
- Optionally add the rank-certificate guarantee as a short theory subsection.

I've packaged the benchmark harness and scripts and can share the raw TSVs. Would a short
meeting work to align settings and decide what goes in? I'm flexible on timing.

Best,
[You]
