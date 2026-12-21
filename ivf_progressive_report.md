# Progressive early-exit on IVF-residual + tiny-groups — first measurement

**Status:** preliminary, 5,000-document subset; the full 417-query/40.9M-vector run is still pending.
Full-scale jobs are queued on Fir (Slurm `12262865`/`12262866`, then `12263059`, with
progressive jobs `12263060`/`12263161`). At the time of writing they are pending behind a long
GPU queue (~4k pending jobs; account fairshare ~0.19), so the full ETA is unknown.
A duplicate full CPU run is now running on Trillium (the same harness, restricted to `pq32` and
`res16_32`, groups of 8, 2^16 centres): HNSW build `3176557`, IVF build `3176565`, TA state
`3176561`, baseline run `3176566`, progressive run `3176567`.
All numbers below are from the same `multi-vector-search` measurement harness that produced
`30.4% → 9.3%`.

## Setup

- LoTTE lifestyle/dev subset: **5,000 documents, 890,413 vectors, 10 queries** (first documents/queries).
- FAISS HNSW M=32, efConstruction=200, `f=1m1024`; TA radius from `ta_state.py`.
- IVF residual PQ 32 B, **2^10 coarse centers** (the subset analogue of 2^16 at full scale),
  groups of 8, radius `small` (= beta x s10 / mean(beta)).
- Baseline run: `ivf_check.py run`; best row **res10_32 / small / g8**. Recall 1.0, missed 0,
  vector/group bound violations 0/0.
- Progressive code-read count is measured with `prog_check.py`; the read mask is checked to match
  the baseline's `read_frac` exactly. The survivor/exact-check set is unchanged.

## Results (median over 10 queries; mean in parentheses)

| configuration | baseline total | + progressive | relative total saving | baseline code component | + progressive code component | relative code saving |
|---|---:|---:|---:|---:|---:|---:|
| IVF residual 32 B, g8, small | 34.47% (36.34%) | **31.12% (33.87%)** | **7.2% (7.9%)** | 17.11% (15.18%) | 14.43% (12.71%) | 14.6% (18.1%) |
| plain PQ32, g8, small | 43.67% (44.35%) | 42.34% (42.97%) | 3.1% (4.1%) | 16.16% (14.34%) | 14.77% (12.96%) | 8.6% (11.5%) |
| IVF residual 32 B, g8, beta | 34.77% (36.68%) | 31.42% (34.21%) | 7.1% (7.8%) | 17.16% (15.32%) | 14.46% (12.85%) | 14.6% (17.8%) |

Plain PQ32 has no per-center metadata cost; the residual variants do. The absolute levels are
not comparable to the full-data 9.3% result: the 5,000-document subset has only 2^10 coarse
centers and looser TA radii (median mean radius 0.979 vs 0.807 on full LoTTE). When the budget is
available, use 2^11 centres for a closer analogue, and 2^16 for the real configuration.

## Why the residual combination is not free

For a residual code `v_hat = c + r_hat`, the $b$-subspace bound used above needs
`||q_s - c_s - r_hat_s||^2` for the read subspaces. The plain PQ bound only needs a query-only
table. The extra `2<c_s, r_hat_s>` term depends on both the center and the code.

- A per-center `2<c_s, r_hat_s>` LUT would cost **26.8% of a linear scan** on this subset
  (median; 90.9% of the 2^10 centers are active), versus a **2.68-point** code saving. At full
  scale the same estimate is worse (~37% of a linear scan with 2^16 centers).
- Storing per-vector per-subspace `T_s` instead would add 32 x 2 B = **64 B/vector**
  (about 2.6 GB at 40.9M vectors) on top of the 36 B/vector residual code; reading it per
  subspace also exceeds the byte saving.
- Computing the 4-D cross term on the fly per code read is worse still.

## Interpretation

1. **Ideal benefit is small but real.** If the subset's relative code saving transfers to the
   full run, the safe estimate is about **0.8-0.9 points of total work** (code component 5.24%
   x ~15-18%), i.e. roughly 9.3% → ~8.5% (median) / 10.4% → ~9.5% (mean).
2. **The straightforward implementation costs more than it saves.** Unless an efficient way to
   obtain the residual per-subspace center terms is found, progressive early-exit should not be
   stacked on the IVF-residual arm.
3. **Progressive is still attractive on the plain-PQ arm** (no center metadata), but the
   plain-PQ+groups baseline is 10.5% total / 3.7% NDC versus 9.3% / 2.0% for IVF-residual+groups;
   progressive's ~3% relative saving on that branch does not close the gap.
4. **Exactness is unaffected.** The baseline run has recall 1.0, missed 0, and 0 bound
   violations; progressive only shortens code reads on a proven partial lower bound.

Raw measurement outputs: `/scratch/liming76/pqopt/ivfprog/results_prog/` on Trillium.
