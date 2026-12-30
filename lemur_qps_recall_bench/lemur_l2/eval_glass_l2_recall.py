"""Candidate recall of LEMUR-L2 Glass-HNSW lists against exact L2 ground truth.

Reads `glass_candidates.npz` (written by `eval_glass.py`: one int array per ef)
and `l2_gt.npz` (`ids` = top-100 passage ids for each of the 417 queries).
Reproduces the measured LEMUR-L2 Glass point used in the presentation plot:
  ef=256, k'=1000 -> recall@10 0.888729, recall@100 0.783933.
Because the rerank is exact and only reorders the candidates, the final recall
after reranking equals this candidate recall.
"""
import argparse
import json

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--cands", default="/scratch/liming76/lemur_lotte/run_l2/glass_candidates.npz")
p.add_argument("--gt", default="/scratch/liming76/lemur_lotte/l2_gt.npz")
p.add_argument("--ks", default="100,1000")
p.add_argument("--out", default="", help="optional JSON output path")
a = p.parse_args()

gt = np.load(a.gt)["ids"][:, :100]
cands = np.load(a.cands)
keys = sorted(cands.files, key=lambda x: int(x[2:]) if x.startswith("ef") and x[2:].isdigit() else 10**9)
out = {}
for key in keys:
    ids = cands[key]
    if ids.ndim != 2 or ids.shape[0] != gt.shape[0]:
        continue
    for kp in [int(x) for x in a.ks.split(",")]:
        if kp > ids.shape[1]:
            continue
        for K in (10, 100):
            hits = sum(np.intersect1d(gt[q, :K], ids[q, :kp]).size for q in range(ids.shape[0]))
            name = f"{key}:kp{kp}:recall@{K}"
            out[name] = hits / (K * ids.shape[0])
            print(f"{key} top-{kp} recall@{K} {out[name]:.8f}", flush=True)
if a.out:
    json.dump(out, open(a.out, "w"), indent=2)
    print("saved", a.out)
