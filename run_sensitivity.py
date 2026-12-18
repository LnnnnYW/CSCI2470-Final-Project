"""Simulation-only extensions. One worker runs a fixed holdout and model seed.
All test sets are fixed at 200/condition. Training subsets are nested and use no held-out active cells.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import pdist
import run_experiment as core

def train_mlp(R,A,q,train,seed,epochs):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(q.shape[1],96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,R.shape[1]+A.shape[1]))
    tr,ta,tq=map(torch.from_numpy,(R[train],A[train],q[train]))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    history=[]
    for _ in range(epochs):
        losses=[]
        for ids in torch.randperm(len(tr)).split(128):
            pred=model(tq[ids]); loss=F.mse_loss(pred[:,:R.shape[1]],tr[ids])+F.binary_cross_entropy_with_logits(pred[:,R.shape[1]:],ta[ids])
            opt.zero_grad();loss.backward(); opt.step();losses.append(loss.item())
        history.append(np.mean(losses))
    with torch.no_grad():
        pred=model(tq)
        residual=tr-pred[:,:R.shape[1]]
    return model.eval(),residual.std(0,unbiased=True),history

def run(hold,seed,out,epochs=60,ae_epochs=65,threads=1):
    torch.set_num_threads(threads); root=Path(out); root.mkdir(parents=True,exist_ok=True)
    R,A,C,P=core.simulate(); full=C!=hold; ctr=(C==hold)&(P==0)
    mr,ma=R[full].mean(0),A[full].mean(0)
    sr,sa=np.maximum(R[full].std(0),.1),np.maximum(A[full].std(0),.1)
    rng=np.random.default_rng(2470+hold)
    ids=rng.choice(np.flatnonzero(full),500,replace=False)
    scale=lambda r,a:((r-mr)/sr,(a-ma)/sa)
    xr,xa=scale(R[ids],A[ids]); bw=[np.median(pdist(xr)),np.median(pdist(xa)),np.median(pdist(np.c_[xr,xa]))]
    rows=[]; traces=[]; ae_rows=[]; params=[]; start=time.perf_counter()
    # One random order per group is reused for the nested subsets; no seed-specific data changes.
    ix={}
    subsampler=np.random.default_rng(8100+hold)
    for c in sorted(set(C[full])):
        for p in range(4): ix[c,p]=subsampler.permutation(np.flatnonzero((C==c)&(P==p)))
    def subset(n):
        ids=np.concatenate([i[:n] for i in ix.values()]); mask=np.zeros(len(R),bool);mask[ids]=True
        return mask
    def fit_enc(d,train,tag):
        core.D=d
        er,zr,mur,sdr,rr=core.fit_ae(R,train,False,seed,ae_epochs)
        ea,za,mua,sda,ra=core.fit_ae(A,train,True,seed+17,ae_epochs)
        # Use all held-out controls at inference; only selected controls for training contexts.
        ctx=np.array([np.r_[zr[(C==c)&(P==0)&(train if c!=hold else ctr)].mean(0),
                             za[(C==c)&(P==0)&(train if c!=hold else ctr)].mean(0)] for c in range(6)],dtype=np.float32)
        q=np.c_[ctx[C],np.eye(4,dtype='float32')[P]].astype('float32')
        ae_rows.append(dict(tag=tag,holdout=hold,seed=seed,latent_dim=d,n_train=int(train.sum()),rna_train_mse=rr,atac_train_bce=ra))
        return (er,mur,sdr),(ea,mua,sda),zr,za,ctx,q
    def score(tag,method,rho,d,n_per,p,pred_r,pred_a):
        test=(C==hold)&(P==p)
        true_r,true_a=R[test],A[test]
        dr,da=true_r.mean(0)-R[ctr].mean(0),true_a.mean(0)-A[ctr].mean(0)
        pr,pa=pred_r.mean(0)-R[ctr].mean(0),pred_a.mean(0)-A[ctr].mean(0)
        tr,ta=scale(true_r,true_a);qr,qa=scale(pred_r,pred_a)
        cov_true=core.cross_cov(tr,ta); cov_pred=core.cross_cov(qr,qa)
        row=dict(study=tag,method=method,rho=rho,latent_dim=d,n_per_group=n_per,holdout=hold,seed=seed,perturbation=p,
            rna_delta_pcc=core.corr(dr,pr),atac_delta_pcc=core.corr(da,pa),
            rna_delta_mse=float(np.mean((dr-pr)**2)),atac_delta_mse=float(np.mean((da-pa)**2)),
            rna_mmd2=core.mmd2(tr,qr,bw[0]),atac_mmd2=core.mmd2(ta,qa,bw[1]),
            joint_mmd2=core.mmd2(np.c_[tr,ta],np.c_[qr,qa],bw[2]),
            cross_cov_rmse=float(np.sqrt(np.mean((cov_true-cov_pred)**2))),
            cov_pcc=core.corr(cov_true.ravel(),cov_pred.ravel()),
            cov_norm_ratio=float(np.linalg.norm(cov_pred)/np.linalg.norm(cov_true)))
        rows.append(row)
        if hold==2 and seed==11 and p==1:
            name=f'{tag}_{method}_{rho}_{d}_{n_per}'.replace(' ','_')
            np.savez_compressed(root/f'example_{name}.npz',true_r=true_r,true_a=true_a,pred_r=pred_r,pred_a=pred_a,control_r=R[ctr],control_a=A[ctr],mr=mr,ma=ma,sr=sr,sa=sa)
    def dump():
        for name,records in [('metrics',rows),('loss',traces),('ae',ae_rows),('parameters',params)]:
            pd.DataFrame(records).to_csv(root/f'{name}.csv',index=False)
    def fit_test(tag,mode,rho,d,n_per,train,enc):
        core.D=d; er,ea,zr,za,ctx,q=enc
        m,hist=core.fit_flow(zr[train],za[train],q[train],mode,seed+123,epochs,rho=rho)
        params.append(dict(study=tag,method=mode,rho=rho,latent_dim=d,n_per_group=n_per,holdout=hold,seed=seed,parameters=sum(p.numel() for p in m.parameters())))
        traces.extend(dict(study=tag,method=mode,rho=rho,latent_dim=d,n_per_group=n_per,holdout=hold,seed=seed,epoch=i+1,loss=v) for i,v in enumerate(hist))
        for p in (1,2,3):
            cond=np.r_[ctx[hold],np.eye(4,dtype='float32')[p]].astype('float32')
            pred_r,pred_a=core.generate(m,cond,mode,er,ea,200,seed*1000+hold*10+p,rho=rho)
            score(tag,mode,rho,d,n_per,p,pred_r,pred_a)
        dump();print(f'{hold}/{seed} {tag} {mode} rho={rho} d={d} n/group={n_per}: {time.perf_counter()-start:.1f}s',flush=True)
    enc=fit_enc(16,full,'full')
    er,ea,zr,za,ctx,q=enc
    # Baseline 1: nearest control context (latent Euclidean) paired active-cell resampling.
    near=min([c for c in range(6) if c!=hold],key=lambda c:np.linalg.norm(ctx[hold]-ctx[c]))
    # Baseline 2: condition-only MLP with Gaussian independent RNA residuals and Bernoulli ATAC.
    mlp,res_sd,hist=train_mlp(R,A,q,full,seed+123,epochs)
    traces.extend(dict(study='baseline',method='Conditional MLP',rho=-1,latent_dim=16,n_per_group=200,holdout=hold,seed=seed,epoch=i+1,loss=v) for i,v in enumerate(hist))
    params.append(dict(study='baseline',method='Conditional MLP',rho=-1,latent_dim=16,n_per_group=200,holdout=hold,seed=seed,parameters=sum(p.numel() for p in mlp.parameters())))
    for p in (1,2,3):
        ng=np.random.default_rng(seed*1000+hold*10+p)
        ids=ng.choice(np.flatnonzero((C==near)&(P==p)),200,replace=True)
        score('baseline','Nearest context resample',-1,16,200,p,R[ids],A[ids])
        cond=np.r_[ctx[hold],np.eye(4,dtype='float32')[p]].astype('float32')
        gen=torch.Generator().manual_seed(seed*1000+hold*10+p)
        with torch.no_grad():
            v=mlp(torch.tensor(cond[None]))
            pr=(v[:,:R.shape[1]]+torch.randn(200,R.shape[1],generator=gen)*res_sd).clamp(min=0).numpy()
            pa=torch.bernoulli(v[:,R.shape[1]:].sigmoid().expand(200,-1),generator=gen).numpy()
        score('baseline','Conditional MLP',-1,16,200,p,pr,pa)
    dump()
    # Exact endpoints are already in the original factorial runs, and are joined during summarization.
    for mode in ('Concat independent','Attention independent'):
        for rho in (.25,.5,.75):
            fit_test('correlation',mode,rho,16,200,full,enc)
    # Only concat is used for one-factor sensitivities to isolate effect and keep compute modest.
    for d in (8,32):
        enc2=fit_enc(d,full,f'dim{d}')
        fit_test('dimension','Concat independent',0.,d,200,full,enc2)
    for n_per in (50,100):
        train=subset(n_per)
        enc2=fit_enc(16,train,f'n{n_per}')
        fit_test('sample_size','Concat independent',0.,16,n_per,train,enc2)
    (root/'config.json').write_text(json.dumps(dict(holdout=hold,seed=seed,epochs=epochs,ae_epochs=ae_epochs,threads=threads,elapsed_seconds=time.perf_counter()-start,nearest_context=near),indent=2))
    print('DONE',hold,seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--holdout',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True);p.add_argument('--epochs',type=int,default=60);p.add_argument('--ae-epochs',type=int,default=65);p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();run(a.holdout,a.seed,a.out,a.epochs,a.ae_epochs,a.threads)
