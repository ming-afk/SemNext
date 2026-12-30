"""Train LEMUR with an L2 (unsquared Chamfer) target: per-token target = -min_v ||q-v||."""
import argparse, json, os, time
import numpy as np
import torch
import lemur.lemur as lm

_orig = lm.single_maxsim

def l2_target(corpus, corpus_counts, queries, block_bytes=None):
    # Tokens are unit-normalized. max dot -> min L2 distance = sqrt(2 - 2*maxdot).
    mx = _orig(corpus, corpus_counts, queries, block_bytes=block_bytes)
    return -torch.sqrt(torch.clamp(2.0 - 2.0 * mx, min=0.0))

lm.single_maxsim = l2_target
from lemur import Lemur

p = argparse.ArgumentParser()
p.add_argument("--emb", default="/scratch/liming76/lotte_colbert/embeddings")
p.add_argument("--out", default="/scratch/liming76/lemur_lotte/run_l2")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
meta = json.load(open(f"{a.emb}/meta.json"))
chunks = meta["chunks"]
lens = [np.load(f"{a.emb}/doclens{c}.npy").astype(np.int32) for c in range(chunks)]
counts_np = np.concatenate(lens); N = int(counts_np.sum())
print("docs", len(counts_np), "vectors", N, flush=True)
t0 = time.time()
train = torch.empty((N, 128), dtype=torch.float32)
off = 0
for c in range(chunks):
    arr = np.load(f"{a.emb}/encoding{c}_float16.npy", mmap_mode="r")
    n = arr.shape[0]
    for s in range(0, n, 1 << 20):
        e = min(s + (1 << 20), n)
        train[off+s:off+e] = torch.from_numpy(np.asarray(arr[s:e], dtype=np.float32))
    off += n
    print(f"loaded chunk {c+1}/{chunks} ({off}/{N}) in {time.time()-t0:.1f}s", flush=True)
assert off == N
Q = np.load(f"{a.emb}/queries_float16.npy").astype(np.float32)
qflat = torch.from_numpy(Q.reshape(-1, 128)); qcounts = torch.full((Q.shape[0],), Q.shape[1], dtype=torch.int32)
lemur = Lemur(index=a.out, device=a.device)
print("fitting LEMUR-L2 ...", flush=True)
tf = time.time(); lemur.fit(train=train, train_counts=torch.from_numpy(counts_np), epochs=a.epochs, verbose=True)
print(f"fit done in {time.time()-tf:.1f}s", flush=True)
W = lemur.W.detach().cpu(); torch.save(W, f"{a.out}/W_cpu.pt")
feats = lemur.compute_features((qflat, qcounts)).detach().cpu().numpy()
np.save(f"{a.out}/query_features.npy", feats)
json.dump(dict(meta=meta, epochs=a.epochs, seed=a.seed, target="L2 Chamfer (mean min unsquared L2)",
               training="corpus-document embeddings (paper Appendix H.1)"), open(f"{a.out}/meta.json", "w"), indent=2)
print("saved W", tuple(W.shape), "features", feats.shape, "DONE", flush=True)
