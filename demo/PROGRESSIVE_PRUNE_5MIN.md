# Progressive PQ pruning — 5-minute live explanation

**Files**
- `python3 demo/progressive_prune_demo.py` — prints the toy table and measured numbers.
- `demo/progressive_prune_demo.png` — the one-slide figure.

Open the figure. The left panel is a toy with 4 subspaces; the right panel is the
measured LoTTE result with the real 32-subspace code.

Let me explain why the progressive certificate is effective.

## 0:00–0:30 — The problem

A flat PQ certificate reads all 32 code bytes for every vector, even when the
vector is obviously far away. That fixed pass is 26.56% of a linear scan by
itself, independent of K. We want to stop reading as soon as we can prove the
vector is outside the current stop radius t.

## 0:30–1:30 — The safe early-exit test

For a vector v, let v-hat be its PQ reconstruction and e = ||v - v-hat|| the
stored reconstruction error. After reading the first b subspaces, define

```
partial_b = sum_{s=1..b} ||q_s - c_s||^2
lower_b   = max(0, sqrt(partial_b) - e)
```

Every partial sum is <= the full sum, so `lower_b` is <= the true distance
`||q - v||`. If `lower_b >= t`, the true distance is also >= t: the vector cannot
be in the result and we stop. We read subspaces in variance order, so the most
informative coordinates come first and the lower bound rises quickly.

## 1:30–3:00 — Walk through the toy table

Stop radius t = 1.0. Lines stop at the first subspace where the bound crosses t;
we never read the rest.

| candidate | error e | lower bounds after 1..4 subspaces | outcome | code read |
|---|---:|---|---|---:|
| A | 0.10 | 1.100, 1.104, 1.108, 1.112 | stops at 1 | 1/4 |
| D | 0.20 | 0.800, 1.145, 1.235, 1.290 | stops at 2 | 2/4 |
| C | 0.20 | 0.100, 0.224, 0.320, 1.108 | stops at 4 | 4/4 |
| B | 0.25 | 0.000, 0.033, 0.096, 0.150 | survives all 4; exact-check | 4/4 |

Points to make:
- A and D are the win: we read only 1–2 of 4 subspaces.
- C still needs all 4; B survives and pays an exact check. Not every vector is
  pruned early — the saving is in the average.
- The test is provably safe; no true result can be skipped.

## 3:00–4:30 — What it buys on the real data

LoTTE, 40.9M vectors, 300 queries, median work as % of one linear scan:

| K | flat PQ32 | progressive | work reduction | implied average subspaces read |
|---:|---:|---:|---:|---:|
| 10 | 31.80% | 21.96% | **30.9%** | ~19.4 of 32 |
| 100 | 44.11% | 37.67% | **14.6%** | ~23.8 of 32 |
| 1000 | 76.11% | 73.02% | **4.1%** | ~28.0 of 32 |

Why the gain shrinks with K: at K=10 the TA stop radius is tight, so the bound
crosses it early. At K=1000 the radius is loose, so most vectors need almost the
full code before they can be rejected.

Two honest caveats:
- This is compressed-code **work**, not strict NDC. Strict NDC barely moves
  (~0.02%) because it does not charge the bound pass.
- The current implementation is a scalar prototype; it is not yet a latency win.
  A batched kernel is the next step.

## 4:30–5:00 — One-sentence takeaway

**Progressive pruning is an early-exit certificate: read subspaces in variance
order and stop as soon as the partial lower bound proves the vector is outside
the stop radius — cutting compressed-bound work by 31% at K=10, 15% at K=100,
and 4% at K=1000.**

## Likely questions

- **Why variance order?** High-variance subspaces contribute more to the squared
  distance, so the bound crosses the radius after fewer reads.
- **Is it exact?** Yes. Every partial bound is a valid lower bound, and any
  vector that is not pruned is exact-checked. The 300-query run had recall 1.0.
- **Why doesn't m=20 help?** m relaxes emission in the iterative LB-sort arm;
  progressive pruning reduces the bound scan. They are different costs.
- **Does it beat flat PQ32?** On this work metric yes; on strict NDC no, and not
  yet on latency.
