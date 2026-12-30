"""Create l2_gt.npz (top-100 passage ids/scores) from the shared LoTTE L2 ground truth.

The L2 objective uses the same ground truth as the Chamfer benchmark; the
existing `.npy` files already hold the top 1000 exact-L2 passages/scores.
"""
import argparse

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--gt-dir", default="/scratch/liming76/lotte_colbert/ground_truth")
p.add_argument("--out", default="/scratch/liming76/lemur_lotte/l2_gt.npz")
p.add_argument("--depth", type=int, default=100)
a = p.parse_args()

ids = np.load(f"{a.gt_dir}/ground_truth_passages_top1000.npy")[:, :a.depth].astype(np.int32)
scores = np.load(f"{a.gt_dir}/ground_truth_scores_top1000.npy")[:, :a.depth].astype(np.float32)
np.savez(a.out, ids=ids, scores=scores)
print("saved", a.out, ids.shape, scores.shape)
