"""Compare exact IP vs exact L2 single-vector retrieval for LEMUR-L2, against L2-Chamfer ground truth."""
import argparse, json, time
import os
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--run", default="/scratch/liming76/lemur_lotte/run_l2")
p.add_argument("--gt", default="/scratch/liming76/lemur_lotte/l2_gt.npz")
p.add_argument("--kmax", type=int, default=50000)
p.add_argument("--device", default="cuda")
a = p.parse_args()

if a.device.startswith("cpu"):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "192")))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_grad_enabled(False)
W = torch.load(f"{a.run}/W_cpu.pt", map_location=a.device).float()
feats = torch.from_numpy(np.load(f"{a.run}/query_features.npy")).to(a.device).float()
gt = np.load(a.gt)["ids"]
wn = (W * W).sum(1)
qn = (feats * feats).sum(1)
print("W", tuple(W.shape), "feats", tuple(feats.shape), flush=True)
for name, x in [("W norm", wn.sqrt()), ("q norm", qn.sqrt())]:
    v = x.cpu().numpy()
    print(name, "min/median/mean/max", float(v.min()), float(np.median(v)), float(v.mean()), float(v.max()), flush=True)

t0 = time.time(); dots = feats @ W.T; print("dots", time.time()-t0, flush=True)
out = {"ip": {}, "l2": {}, "kmax": a.kmax, "shapes": [list(W.shape), list(feats.shape)]}
for metric in ["ip", "l2"]:
    # IP: largest dot.  L2^2 = const(q) + ||w||^2 - 2 q.w: ranking only needs ||w||^2 - 2q.w.
    score = dots if metric == "ip" else (-2.0 * dots + wn[None, :])
    t0 = time.time()
    vals, ids = torch.topk(score, a.kmax, dim=1, largest=(metric == "ip"))
    ids = ids.cpu().numpy()
    print(metric, "topk", time.time()-t0, flush=True)
    for kk in [10, 100]:
        true = gt[:, :kk]
        for kp in [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]:
            if kp > ids.shape[1]: continue
            hits = 0
            for q in range(ids.shape[0]):
                hits += np.intersect1d(true[q], ids[q, :kp]).size
            out[metric][f"recall@{kk}_k{kp}"] = hits / (kk * ids.shape[0])
            print(metric, f"recall@{kk} in top-{kp}: {out[metric][f'recall@{kk}_k{kp}']:.4f}", flush=True)
json.dump(out, open(f"{a.run}/retrieval_metric_results.json", "w"), indent=2)
