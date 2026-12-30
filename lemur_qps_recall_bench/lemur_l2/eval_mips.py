"""Exact single-vector MIPS candidate evaluation for LEMUR on LoTTE."""
import argparse, json, time
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--run", default="/scratch/liming76/lemur_lotte/run1")
p.add_argument("--kmax", type=int, default=2000)
p.add_argument("--device", default="cuda")
p.add_argument("--gt", default="")
p.add_argument("--out", default="")
a = p.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_grad_enabled(False)
W = torch.load(f"{a.run}/W_cpu.pt", map_location=a.device).float()
feats = torch.from_numpy(np.load(f"{a.run}/query_features.npy")).to(a.device).float()
gt = np.load(a.gt if a.gt else f"{a.run}/maxsim_gt.npz")
gt_ids = gt["ids"]
print("W", tuple(W.shape), "feats", tuple(feats.shape), flush=True)

t0 = time.time()
scores = feats @ W.T
print("scores", tuple(scores.shape), "time", time.time()-t0, flush=True)
top = torch.topk(scores, a.kmax, dim=1)
ids = top.indices.cpu().numpy()
vals = top.values.cpu().numpy()
np.savez(a.out if a.out else f"{a.run}/mips_candidates.npz", ids=ids, scores=vals)
# candidate recall of true top-10/100
for kk in [10, 100]:
    true = gt_ids[:, :kk]
    for kp in [kk, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]:
        hits = 0
        if kp > ids.shape[1]:
            continue
        for q in range(ids.shape[0]):
            hits += np.intersect1d(true[q], ids[q, :kp]).size
        print(f"candidate recall@{kk} in top-{kp}: {hits/(kk*ids.shape[0]):.4f}", flush=True)
# recall if we just take top-k of the single-vector score
for kk in [10, 100]:
    hits = 0
    for q in range(ids.shape[0]):
        hits += np.intersect1d(gt_ids[q, :kk], ids[q, :kk]).size
    print(f"single-vector LEMUR recall@{kk}: {hits/(kk*ids.shape[0]):.4f}", flush=True)
