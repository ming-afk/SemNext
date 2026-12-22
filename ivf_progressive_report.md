# Progressive early-exit on IVF-residual + tiny-groups — full LoTTE measurement

**Status:** complete. Full LoTTE lifestyle/dev run: 417 queries, 268,893 documents, 40,925,212
vectors. All numbers below use the `multi-vector-search` measurement harness that produced
`30.4% → 9.3%`, run on Trillium.

## Setup

- FAISS HNSW M=32, efConstruction=200, `f=1m1024`; TA state from `ta_state.py`.
- IVF residual PQ 32 B, **2^16 coarse centres**, groups of 8, radius `small`
  (= beta x s10 / mean(beta)); baseline `ivf_check.py run`.
- Progressive code-read count from `prog_check.py`. The read masks match the baseline's
  `read_frac` (max per-query difference 2.7e-7). The survivor/exact-check set is unchanged.
- Exactness: baseline recall 1.0 on every query, missed 0, vector/group bound violations 0/0.

## Full results (all 417 queries)

| quantity | baseline | + progressive | change |
|---|---:|---:|---:|
| total work, % of linear scan | 9.323% median (10.318% mean) | **8.056% (8.957%)** | **-13.8% median (-13.7% mean)** |
| code-read component | 4.432% median (5.282% mean) | **3.102% (3.921%)** | **-29.7% median (-28.8% mean)** |
| read fraction (vector,query pairs) | 15.76% median (18.78% mean) | — | — |
| exact NDC / real distances | 2.00% median | 2.00% | unchanged |

The baseline median 9.323% matches the published `9.3%` figure and the code component
(5.28% mean vs 5.24%) matches its reported breakdown, so the setup is aligned.

**Ideal result:** if the residual partial bound were free, progressive early-exit would cut
total work by **~1.27 points** (9.323% -> 8.056%) and code-read work by ~29.7% (median), with
exactness unchanged.

## Why this is not free in the residual kernel

For residual codes `v_hat = c + r_hat`, the b-subspace partial bound needs
`||q_s - c_s - r_hat_s||^2` for every read subspace. Unlike plain PQ, the term
`2<c_s, r_hat_s>` depends on both the center and the code.

- **Per-center cross-term LUT:** would cost **20.46% of a linear scan** (median; mean 20.22%),
  because 49.9% of the 2^16 centers are active per query. That is far larger than the 1.27-point
  ideal total saving.
- **Per-vector per-subspace `T_s`:** 32 x 2 B = **64 B/vector** (about 2.6 GB at 40.9M vectors)
  on top of the 36 B/vector residual code; reading it per subspace also exceeds the byte saving.
- **On-the-fly 4-D cross term:** worse than either.

So the ideal ~1.3-point saving cannot be realized by the straightforward residual
implementation. Progressive remains attractive on the plain-PQ branch, which needs only a
query-only table; on the earlier 5K-document subset, plain-PQ+g8+progressive cut the code
component by ~8.6% median (total ~3.1%), but the full plain-PQ+groups baseline is 10.5% total
and 3.7% NDC versus 9.3% total and 2.0% NDC for IVF-residual+groups.

## 5K-document subset check

The preliminary 5,000-document/890,413-vector/10-query subset (2^10 centres) gave a smaller
relative saving, because its TA radii were looser (mean radius 0.979 vs 0.807 on full LoTTE):

| config | baseline total | + progressive | total saving | baseline code | + progressive code | code saving |
|---|---:|---:|---:|---:|---:|---:|
| residual 32 B, g8, small | 34.47% | 31.12% | 7.2% median / 7.9% mean | 17.11% | 14.43% | 14.6% / 18.1% |
| plain PQ32, g8, small | 43.67% | 42.34% | 3.1% / 4.1% | 16.16% | 14.77% | 8.6% / 11.5% |

The full run is the authoritative result; the subset underpredicted the ideal full saving.

## Bottom line

1. **Ideal progressive early-exit does reduce the full configuration's code-read work:** -29.7%
   median in the code component and -13.8% median in total work, with exactness intact.
2. **Residual metadata is the blocker:** the per-center term needed for the residual partial
   bound costs ~20% of a linear scan, far above the ~1.3-point ideal saving. Straightforward
   implementations are net losses.
3. **NDC does not move:** progressive changes only compressed-code reads; the exact-distance count
   is unchanged. If the paper's primary metric is NDC, this optimization should not be sold as an
   NDC improvement.
4. Progress is therefore: use progressive on the plain-PQ arm, or find a cheaper residual
   partial bound (e.g. a tighter/grouped center-term table) before combining it with IVF residuals.

Raw outputs: `/scratch/liming76/pqopt/ivf_full_cpu/` (results, progressive parts, logs).
