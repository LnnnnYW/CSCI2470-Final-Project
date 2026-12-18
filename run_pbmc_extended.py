"""Full 6,000-cell real-data experiment. No biological perturbation labels are used.
One worker for each seed; preprocessing and test cells are fixed across all runs.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.spatial.distance import pdist
import run_experiment as core
from run_sensitivity import train_mlp

def run(data,seed,out,epochs=60,ae_epochs=65,threads=1):
    torch.set_num_threads(threads); start=time.perf_counter()
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    with np.load(data) as f:
        R,A,C,full=f['rna'],f['atac'],f['cluster'],f['train'].astype(bool)
    N=int(full.sum()); q=np.eye(4,dtype='float32')[C]
    mr,ma=R[full].mean(0),A[full].mean(0);sr,sa=np.maximum(R[full].std(0),.1),np.maximum(A[full].std(0),.1)
    scale=lambda r,a:((r-mr)/sr,(a-ma)/sa)
    rng=np.random.default_rng(2470);ids=rng.choice(np.flatnonzero(full),500,replace=False)
    xr,xa=scale(R[ids],A[ids]);bw_r,bw_a,bw_joint=[np.median(pdist(t)) for t in [xr,xa,np.c_[xr,xa]]]
    rows=[];traces=[];ae_rows=[];params=[]
    test_size=np.bincount(C[~full],minlength=4);largest=int(test_size.argmax())
    order={c:np.random.default_rng(8100+c).permutation(np.flatnonzero(full&(C==c))) for c in range(4)}
    def subset(n):
        # Largest-remainder allocation provides exact sample size and preserves cluster proportions.
        counts=np.array([len(order[c]) for c in range(4)]); exact=n*counts/N
        alloc=np.floor(exact).astype(int)
        for c in np.argsort(-(exact-alloc))[:n-alloc.sum()]:alloc[c]+=1
        ids=np.concatenate([order[c][:alloc[c]] for c in range(4)])
        mask=np.zeros(len(R),bool);mask[ids]=True;assert mask.sum()==n
        return mask
    def fit_enc(d,train,tag):
        core.D=d
        er,zr,mur,sdr,rr=core.fit_ae(R,train,False,seed,ae_epochs)
        ea,za,mua,sda,ra=core.fit_ae(A,train,True,seed+17,ae_epochs)
        ae_rows.append(dict(study=tag,seed=seed,latent_dim=d,n_train=int(train.sum()),rna_train_mse=rr,atac_train_bce=ra))
        return (er,mur,sdr),(ea,mua,sda),zr,za
    def score(study,method,rho,d,n_train,c,pr,pa):
        te=(~full)&(C==c);tr,ta=R[te],A[te]
        x,y=scale(tr,ta);u,v=scale(pr,pa)
        ct,cp=core.cross_cov(x,y),core.cross_cov(u,v)
        rows.append(dict(study=study,method=method,rho=rho,latent_dim=d,n_train=n_train,seed=seed,cluster=c,n=len(tr),
            rna_pcc=core.corr(tr.mean(0),pr.mean(0)),atac_pcc=core.corr(ta.mean(0),pa.mean(0)),
            rna_mean_mse=float(np.mean((tr.mean(0)-pr.mean(0))**2)),atac_mean_mse=float(np.mean((ta.mean(0)-pa.mean(0))**2)),
            rna_mmd2=core.mmd2(x,u,bw_r),atac_mmd2=core.mmd2(y,v,bw_a),joint_mmd2=core.mmd2(np.c_[x,y],np.c_[u,v],bw_joint),
            cross_cov_rmse=float(np.sqrt(np.mean((ct-cp)**2))),cov_pcc=core.corr(ct.ravel(),cp.ravel()),
            cov_norm_ratio=float(np.linalg.norm(cp)/np.linalg.norm(ct))))
        if seed==11 and c==largest and study in ['main','baseline']:
            name=method.lower().replace(' ','_').replace('-','_')
            np.savez_compressed(root/f'example_{name}.npz',true_r=tr,true_a=ta,pred_r=pr,pred_a=pa,mr=mr,ma=ma,sr=sr,sa=sa)
    def dump():
        for f,dd in [('metrics',rows),('training_loss',traces),('autoencoder_loss',ae_rows),('parameters',params)]:
            pd.DataFrame(dd).to_csv(root/f'{f}.csv',index=False)
    def fit_test(study,mode,rho,d,train,enc,explicit_rho=None):
        core.D=d;er,ea,zr,za=enc
        m,hist=core.fit_flow(zr[train],za[train],q[train],mode,seed+123,epochs,rho=explicit_rho)
        params.append(dict(study=study,method=mode,rho=rho,latent_dim=d,n_train=int(train.sum()),seed=seed,parameters=sum(p.numel() for p in m.parameters())))
        traces.extend(dict(study=study,method=mode,rho=rho,latent_dim=d,n_train=int(train.sum()),seed=seed,epoch=i+1,loss=v) for i,v in enumerate(hist))
        for c,n in enumerate(test_size):
            pr,pa=core.generate(m,np.eye(4,dtype='float32')[c],mode,er,ea,int(n),seed*1000+c,rho=explicit_rho)
            score(study,mode,rho,d,int(train.sum()),c,pr,pa)
        dump();print(f'{seed} {study} {mode} rho={rho} d={d} n_train={train.sum()} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    # Same resampled row indices for paired and shuffled baselines so marginal empirical
    # distributions are exactly identical; only the cross-modal pairing changes.
    mlp,res_sd,hist=train_mlp(R,A,q,full,seed+123,epochs)
    params.append(dict(study='baseline',method='Conditional MLP',rho=-1,latent_dim=0,n_train=N,seed=seed,parameters=sum(p.numel() for p in mlp.parameters())))
    traces.extend(dict(study='baseline',method='Conditional MLP',rho=-1,latent_dim=0,n_train=N,seed=seed,epoch=i+1,loss=v) for i,v in enumerate(hist))
    for c,n in enumerate(test_size):
        g=np.random.default_rng(seed*1000+c)
        ix=g.choice(np.flatnonzero(full&(C==c)),int(n),replace=True)
        score('baseline','Paired resample',-1,0,N,c,R[ix],A[ix])
        score('baseline','Shuffled resample',-1,0,N,c,R[ix],A[ix][g.permutation(len(ix))])
        gen=torch.Generator().manual_seed(seed*1000+c)
        with torch.no_grad():
            pred=mlp(torch.tensor(np.eye(4,dtype='float32')[c][None]))
            pr=(pred[:,:R.shape[1]]+torch.randn(int(n),R.shape[1],generator=gen)*res_sd).clamp(min=0).numpy()
            pa=torch.bernoulli(pred[:,R.shape[1]:].sigmoid().expand(int(n),-1),generator=gen).numpy()
        score('baseline','Conditional MLP',-1,0,N,c,pr,pa)
    dump()
    enc=fit_enc(16,full,'full')
    for mode in core.METHODS:
        rho=0 if mode in ('Independent','Concat independent','Attention independent') else 1
        fit_test('main',mode,rho,16,full,enc)
    for mode in ('Concat independent','Attention independent'):
        for rho in (.25,.5,.75):
            fit_test('correlation',mode,rho,16,full,enc,explicit_rho=rho)
    for d in (8,32):
        new_enc=fit_enc(d,full,f'dim{d}')
        fit_test('dimension','Concat independent',0,d,full,new_enc)
    for n in (N//4,N//2):
        train=subset(n);new_enc=fit_enc(16,train,f'n{n}')
        fit_test('sample_size','Concat independent',0,16,train,new_enc)
    (root/'config.json').write_text(json.dumps(dict(seed=seed,epochs=epochs,ae_epochs=ae_epochs,threads=threads,elapsed_seconds=time.perf_counter()-start,n_train=N,n_test=int((~full).sum())),indent=2))
    print('DONE',seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='real/pbmc_subset.npz');p.add_argument('--seed',type=int,required=True);p.add_argument('--out',required=True);p.add_argument('--epochs',type=int,default=60);p.add_argument('--ae-epochs',type=int,default=65);p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();run(a.data,a.seed,a.out,a.epochs,a.ae_epochs,a.threads)
