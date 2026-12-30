"""Build a Glass HNSW index over LEMUR document weights and time/record candidate search."""
import argparse, json, time
import numpy as np
import torch
import glass
from lemur import Lemur

p = argparse.ArgumentParser()
p.add_argument("--run", default="/scratch/liming76/lemur_lotte/run1")
p.add_argument("--emb", default="/scratch/liming76/lotte_colbert/embeddings")
p.add_argument("--threads", type=int, default=192)
p.add_argument("--efs", default="16,32,64,128,256")
p.add_argument("--kmax", type=int, default=1000)
p.add_argument("--R", type=int, default=64)
p.add_argument("--L", type=int, default=800)
p.add_argument("--quant", default="SQ8U")
p.add_argument("--out", default="/scratch/liming76/lemur_lotte/run1/glass_candidates.npz")
a = p.parse_args()

torch.set_num_threads(a.threads)
Wt = torch.load(f"{a.run}/W_cpu.pt", map_location="cpu").float().contiguous()
W = Wt.numpy()
feats = np.load(f"{a.run}/query_features.npy").astype(np.float32, copy=False)
print("W", W.shape, "feats", feats.shape, flush=True)
Q = np.load(f"{a.emb}/queries_float16.npy").astype(np.float32)
qflat = Q.reshape(-1, 128)
qcounts = np.full((Q.shape[0],), Q.shape[1], dtype=np.int32)

# Time query feature extraction on CPU using the LEMUR MLP.
lemur = Lemur(index=a.run, device="cpu")
lemur.load_mlp()
lemur.load_w()
qflat_t = torch.from_numpy(np.ascontiguousarray(qflat))
qc_t = torch.from_numpy(qcounts)
t0 = time.time()
cpu_feats = lemur.compute_features((qflat_t, qc_t)).numpy()
print("CPU features", time.time()-t0, "s; max abs diff vs saved",
      float(np.abs(cpu_feats - feats).max()), flush=True)
# per-query feature time
ts = []
for i in range(Q.shape[0]):
    qi = torch.from_numpy(np.ascontiguousarray(qflat[i*Q.shape[1]:(i+1)*Q.shape[1]]))
    ci = torch.from_numpy(np.array([Q.shape[1]], dtype=np.int32))
    t = time.time(); lemur.compute_features((qi, ci)); ts.append(time.time()-t)
print("feature per-query median ms", float(np.median(ts))*1000, flush=True)

glass.set_num_threads(a.threads)
t0 = time.time()
index = glass.Index(index_type="HNSW", metric="IP", R=a.R, L=a.L, quant=a.quant)
graph = index.build(W)
build_s = time.time()-t0
print("graph built in", build_s, "s", flush=True)
searcher = glass.Searcher(graph=graph, data=W, metric="IP", quantizer=a.quant)
searcher.set_ef(64)
# use the CPU-computed features for consistency
search_feats = np.ascontiguousarray(cpu_feats)

results = {}
timing = {}
for ef in [int(x) for x in a.efs.split(",")]:
    searcher.set_ef(ef)
    # warmup
    _ = searcher.batch_search(search_feats[:8].copy(), 10)
    t0 = time.time()
    ids, dists = searcher.batch_search(search_feats.copy(), a.kmax)
    dt = time.time()-t0
    results[f"ef{ef}"] = ids.astype(np.int32)
    timing[f"ef{ef}"] = dict(batch_s=dt, qps=Q.shape[0]/dt)
    print("ef", ef, "batch", dt, "s  qps", Q.shape[0]/dt, flush=True)

# single-thread per-query latency at ef=64
searcher.set_ef(64)
glass.set_num_threads(1)
st = []
for q in range(Q.shape[0]):
    t0 = time.time(); searcher.search(search_feats[q], a.kmax); st.append(time.time()-t0)
single = dict(median_ms=float(np.median(st))*1000, mean_ms=float(np.mean(st))*1000)
print("single-thread search ef64 median ms", single, flush=True)
np.savez(a.out, **results)
json.dump(dict(build_s=build_s, timing=timing, threads=a.threads, R=a.R, L=a.L, quant=a.quant,
               single_thread_ef64=single), open(a.out+".json", "w"), indent=2)
print("saved", a.out, flush=True)
