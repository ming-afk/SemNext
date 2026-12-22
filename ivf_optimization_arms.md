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

## Arm 2 — group k-means iterations (running)

Change: rebuild the same 2^16-centre groups with **32 k-means iterations** instead of 8,
same group target (8), same group code bytes (32 B). Build running on Trillium; result pending.

## Planned arms (one at a time, not mixed)

1. group-bound representation: 16 B group codes (done, rejected)
2. group construction quality: more group k-means iterations (running)
3. adaptive group size / cap / balanced construction
4. per-document exact-check aggregation / early exit
5. code byte and metadata compression (packed 4-bit, 1 B error/T, etc.)
6. quantizer quality (OPQ / two-level RQ / 4-bit) — mainly check/NDC and progressive
7. residual progressive center-term workaround
8. TA scoring early-stop / document-level certificate

Raw arm outputs: `/scratch/liming76/pqopt/ivf_group16/` (arm 1) and
`/scratch/liming76/pqopt/ivf_giters32/` (arm 2, pending).
