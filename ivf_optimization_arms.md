# IVF-residual + groups optimization arms — running log

Baseline: full LoTTE, 417 queries, 268,893 docs, 40,925,212 vectors, IVF residual 32 B,
2^16 centres, groups of 8, `small` radii. Full 417-query median total work **9.323%**
(mean 10.318%); groups 2.44%, codes 4.43%, read fraction 15.76%; exactness recall 1.0,
0 missed, 0/0 violations. Every arm below keeps the same data, HNSW/TA state, centres,
copies and query set; only the named change is isolated.

## Arm 1 — 16 B group-direction codes (rejected)

Change: rebuild the 32 B group-direction PQ code at 16 B; keep the same group assignments.
A smaller code reduces group-bound work but widens the angular group radius.

| quantity (median) | baseline | arm 1 |
|---|---:|---:|
| total work | 9.323% | **13.212%** |
| code component | 4.43% | 8.930% |
| read fraction | 15.76% | 31.75% |
| group-bound component | 2.44% | 1.41% |
| recall / missed / violations | 1.0 / 0 / 0/0 | 1.0 / 0 / 0/0 |

Group code theta median rose from 0.496 to 0.652 rad (p90 0.670 -> 0.779), so the code-read
increase dwarfed the group-bound saving. Exactness remained intact. Rejected.

## Observation from arm 1: groups are badly unbalanced

Using the baseline group assignments/sizes:

- 5,144,240 groups, mean 7.96 vectors/group, median 6, **max 81**.
- **68.3% of vectors are in groups larger than 8**; 29.6% are in groups larger than 16.
- Weighted theta for groups >8 is ~0.586 rad vs ~0.498 for groups <=8.
- Splitting every group into a cap of 8 would produce ~7.75M groups (1.51x group count);
  cap 16 would produce ~5.72M (1.11x). This is the motivation for the next group arms.

## Arm 2 — group k-means iterations (no meaningful benefit)

Change: rebuild the same 2^16-centre groups with **32 k-means iterations** instead of 8,
same group target (8), same group code bytes (32 B).

Result (full 417 queries): group sizes were essentially unchanged (`mean 7.956`, median 6,
max 81), theta median 0.496 / p90 0.670, and total work moved from 9.3227% to **9.3170%**
median (mean 10.318% -> 10.313%). Code component 4.4319% -> 4.4267%; group-bound component
unchanged; read fraction 15.758% -> 15.739%. Exactness unchanged. This is a **0.06% relative**
change, i.e. noise-level; more k-means iterations do not fix the unbalanced groups.

## Arm 3 — split oversized groups (cap 16): slight win

Change: split only groups with more than 16 vectors into subgroups targeting 16; keep all
other groups and the same 32 B group codebook. Result: 5,722,985 groups (baseline
5,144,240), mean 7.15, max 52, theta median 0.4898 vs 0.4959 baseline.

| quantity (median, full 417 queries) | baseline | arm 3 |
|---|---:|---:|
| total work | 9.3227% | **9.1796%** |
| code component | 4.4319% | **4.0260%** |
| group-bound component | 2.4385% | 2.7093% |
| read fraction | 15.758% | 14.315% |
| recall / missed / violations | 1.0 / 0 / 0/0 | 1.0 / 0 / 0/0 |

Mean total work fell 10.318% -> 10.159%. The code saving (~0.41 points) was partly offset
by the 11% larger group count (~0.27 points); net saving **0.143 points median** (1.5%
relative). Exactness intact. This is a positive but small arm; the group-count penalty
means the optimum is likely near this cap.

## Arm 4 — 1-byte error and 1-byte T metadata: best standalone arm so far

Change: compress the residual code's two fp16 metadata fields to one byte each, leaving the
32 B code payload, groups, centers and HNSW/TA state unchanged:

- error: store an 8-bit conservative upper bound (`e_hat >= e`);
- `T`: store an 8-bit quantized value and add its maximum quantization error to the bound
  slack (`sl`), so the lower bound stays valid;
- code cost changes from `(B + 4)/128` to `(B + 2)/128`.

| quantity (median, full 417 queries) | baseline | arm 4 |
|---|---:|---:|
| total work | 9.3227% | **9.0799%** |
| code component | 4.4319% | **4.1856%** |
| check component | 0.1740% | 0.1796% |
| found component | 0.0340% | 0.0340% |
| read fraction | 15.758% | 15.758% |
| recall / missed / violations | 1.0 / 0 / 0/0 | 1.0 / 0 / 0/0 |

Mean total work: 10.318% -> 10.041%. Net saving **0.243 points median** (2.6% relative).
The slightly wider check component is the expected cost of rounding error/T; exactness is
preserved and the code-read/group components are unchanged. This is the best standalone arm
so far, ahead of cap-16 splitting.

## Planned arms (one at a time, not mixed)

1. group-bound representation: 16 B group codes (done, rejected)
2. group construction quality: more group k-means iterations (done, negligible)
3. adaptive group size / cap / balanced construction (cap-16 done, +0.14 points; balanced still open)
4. per-document exact-check aggregation / early exit (check-only one-query screen: negligible; lazy code pass still open)
5. code byte and metadata compression (1 B error/T done, +0.24 points; packed 4-bit / code bits open)
6. quantizer quality (OPQ / two-level RQ / 4-bit) — mainly check/NDC and progressive
7. residual progressive center-term workaround
8. TA scoring early-stop / document-level certificate

Raw arm outputs: `/scratch/liming76/pqopt/ivf_group16/` (arm 1),
`/scratch/liming76/pqopt/ivf_giters32/` (arm 2), and
`/scratch/liming76/pqopt/ivf_cap16/` (arm 3), and
`/scratch/liming76/pqopt/ivf_meta1/` (arm 4).
