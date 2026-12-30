import numpy as np, torch, time
run='/scratch/liming76/lemur_lotte/run_l2'
gt=np.load('/scratch/liming76/lemur_lotte/l2_gt.npz')['ids'][:,:100]
W=torch.load('/scratch/liming76/lemur_lotte/run_l2/W_cpu.pt',map_location='cuda').float()
F=torch.from_numpy(np.load('/scratch/liming76/lemur_lotte/run_l2/query_features.npy')).to('cuda').float()
torch.backends.cuda.matmul.allow_tf32=False
t=time.time(); scores=F@W.T; print('scores',time.time()-t,flush=True)
KMAX=250000
t=time.time(); ids=torch.topk(scores,KMAX,dim=1).indices.cpu().numpy(); print('topk',time.time()-t,flush=True)
for kp in [50000,100000,150000,200000,250000]:
    for K in [10,100]:
        true=gt[:,:K]; hits=0
        for q in range(ids.shape[0]):
            hits += np.intersect1d(true[q],ids[q,:kp]).size
        print('cand recall@%d top-%d'%(K,kp), hits/(K*ids.shape[0]), flush=True)
