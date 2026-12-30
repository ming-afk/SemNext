"""L2 Chamfer rerank of LEMUR-L2 candidate sets, single-thread timing and recall."""
import argparse, json, os, time
import numpy as np
import torch
from l2rerank import L2Reranker

p = argparse.ArgumentParser()
p.add_argument("--emb", default="/scratch/liming76/lotte_colbert/embeddings")
p.add_argument("--gt", default="/scratch/liming76/lemur_lotte/l2_gt.npz")
p.add_argument("--cands", nargs="+", required=True)
p.add_argument("--ks", default="100,200,500,1000,2000")
p.add_argument("--threads", type=int, default=1)
p.add_argument("--out", default="/scratch/liming76/lemur_lotte/rerank_l2_results.json")
p.add_argument("--keys", default="")
a = p.parse_args()

gt = np.load(a.gt)
gt_ids = gt["ids"]
Q = np.load(f"{a.emb}/queries_float16.npy").astype(np.float32)
Q = np.ascontiguousarray(Q)
meta = json.load(open(f"{a.emb}/meta.json"))
lens = np.concatenate([np.load(f"{a.emb}/doclens{c}.npy") for c in range(meta["chunks"])]).astype(np.int32)
N = int(lens.sum())
print("loading corpus tokens", N, flush=True)
t0 = time.time()
train = np.empty((N, 128), dtype=np.float32)
off = 0
for c in range(meta["chunks"]):
    arr = np.load(f"{a.emb}/encoding{c}_float16.npy", mmap_mode="r")
    n = arr.shape[0]
    for s in range(0, n, 1 << 20):
        e = min(s + (1 << 20), n)
        train[off+s:off+e] = np.asarray(arr[s:e], dtype=np.float32)
    off += n
    print(f"loaded chunk {c+1}/{meta['chunks']} {off}/{N} in {time.time()-t0:.1f}s", flush=True)
assert off == N
train = np.ascontiguousarray(train)
print("building reranker", flush=True)
reranker = L2Reranker(train, np.ascontiguousarray(lens))
print("reranker ready", time.time()-t0, flush=True)

out = {}
for path in a.cands:
    candfile = np.load(path)
    for key in candfile.files:
        if key == "scores":
            continue
        if a.keys and key not in a.keys.split(","):
            continue
        ids = candfile[key]
        if ids.ndim != 2 or ids.shape[0] != Q.shape[0]:
            continue
        name = os.path.basename(path).replace(".npz", "") + ":" + key
        for K in [10, 100]:
            true = gt_ids[:, :K]
            hits = sum(np.intersect1d(true[q], ids[q]).size for q in range(ids.shape[0]))
            out[name + f":cand_recall@{K}_all"] = hits / (K * ids.shape[0])
        for kp in [int(x) for x in a.ks.split(",")]:
            if kp > ids.shape[1]:
                continue
            t0 = time.time()
            top = reranker.rerank(np.ascontiguousarray(Q), np.ascontiguousarray(ids[:, :kp].astype(np.int32)), 100, a.threads)
            dt = time.time()-t0
            for K in [10, 100]:
                hits = sum(np.intersect1d(gt_ids[q, :K], top[q, :K]).size for q in range(top.shape[0]))
                out[name + f":recall@{K}@k{kp}"] = hits / (K * top.shape[0])
            out[name + f":rerank_s@k{kp}"] = dt
            print(name, "k", kp, "time", dt, "recall10", out[name+f":recall@10@k{kp}"],
                  "recall100", out[name+f":recall@100@k{kp}"], flush=True)
json.dump(out, open(a.out, "w"), indent=2)
print("saved", a.out, flush=True)
