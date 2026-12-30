"""Measure Glass query search at 1 and 40 threads after building at full thread count."""
import argparse, json, time
import numpy as np
import torch
import glass

p = argparse.ArgumentParser()
p.add_argument("--run", default="/scratch/liming76/lemur_lotte/run1")
p.add_argument("--threads", type=int, default=192)
p.add_argument("--efs", default="64,256")
p.add_argument("--kmax", type=int, default=1000)
p.add_argument("--out", default="/scratch/liming76/lemur_lotte/run1/glass_single.json")
a = p.parse_args()
Wt = torch.load(f"{a.run}/W_cpu.pt", map_location="cpu").float().contiguous()
W = Wt.numpy()
feats = np.ascontiguousarray(np.load(f"{a.run}/query_features.npy").astype(np.float32))
glass.set_num_threads(a.threads)
idx = glass.Index(index_type="HNSW", metric="IP", R=64, L=800, quant="SQ8U")
t0 = time.time(); graph = idx.build(W); build = time.time()-t0
print("built", build, flush=True)
s = glass.Searcher(graph=graph, data=W, metric="IP", quantizer="SQ8U")
outs = {}
for t in [1, 40]:
    glass.set_num_threads(t)
    for ef in [int(x) for x in a.efs.split(",")]:
        s.set_ef(ef)
        _ = s.batch_search(feats[:8].copy(), 10)
        t0 = time.time(); ids, d = s.batch_search(feats.copy(), a.kmax); dt = time.time()-t0
        key = f"threads{t}_ef{ef}"
        outs[key] = dict(batch_s=dt, per_query_ms=dt/feats.shape[0]*1000, qps=feats.shape[0]/dt)
        print(key, outs[key], flush=True)
json.dump(dict(build_s=build, results=outs), open(a.out, "w"), indent=2)
