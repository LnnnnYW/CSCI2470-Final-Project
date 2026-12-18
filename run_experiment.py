"""Reduced, original implementation of MultiFlow-inspired conditional paired flow matching.
Run: python run_experiment.py --out results
No real biological observations are used in the primary experiment.
"""
import argparse, json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.special import expit
import torch
from torch import nn
import torch.nn.functional as F

METHODS = ("Independent", "Shared source", "Concat", "Cross-attention", "Concat independent", "Attention independent")
D = 16

def simulate(seed=2470, n_per_group=200):
    """Paired RNA counts and binary ATAC, with common and modality-specific factors.
    The six cell contexts lie along a continuum; perturbation effects vary with context.
    Each condition contains independently sampled cells (not before/after pairs).
    """
    rng = np.random.default_rng(seed)
    k, g, a = 6, 96, 160
    # Dense shared loadings plus independent residual factors.
    wr = rng.normal(0,.31,(k,g)); wa = rng.normal(0,.48,(k,a))
    ur = rng.normal(0,.18,(3,g)); ua = rng.normal(0,.24,(3,a))
    shifts = rng.normal(0,.72,(3,k))
    interactions = rng.normal(0,.30,(3,k))
    r0 = rng.normal(.75,.44,g); a0 = rng.normal(-1.65,.5,a)
    rs, ats, cs, ps = [], [], [], []
    for c, x in enumerate(np.linspace(-1,1,6)):
        context = np.array([1.5*x, .8*x*x, np.sin(1.5*x), .7*np.cos(x), -.5*x, .2])
        for p in range(4):
            h = rng.normal(size=(n_per_group,k))
            # Correlated mixture component produces heterogeneous coordinated responses.
            state = rng.choice([-1.,1.], size=(n_per_group,1))
            h = h + state*np.array([.8, .5, -.7, .2, .6, 0])
            if p:
                h = h + shifts[p-1] + x*interactions[p-1]
                h[:, (p-1)%k] *= 1.35
            h = h + context
            rlog = r0 + h@wr + rng.normal(size=(n_per_group,3))@ur
            alog = a0 + h@wa + rng.normal(size=(n_per_group,3))@ua
            counts = rng.poisson(np.exp(np.clip(rlog,-3,3.3)))
            r = np.log1p(counts).astype('float32')
            a_bin = rng.binomial(1,expit(alog)).astype('float32')
            rs.append(r); ats.append(a_bin)
            cs.extend([c]*n_per_group); ps.extend([p]*n_per_group)
    return np.concatenate(rs),np.concatenate(ats),np.array(cs),np.array(ps)

class AE(nn.Module):
    def __init__(self, inp, binary):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(inp,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,D))
        self.dec = nn.Sequential(nn.Linear(D,48),nn.SiLU(),nn.Linear(48,96),nn.SiLU(),nn.Linear(96,inp))
        self.binary=binary
    def forward(self,x): return self.dec(self.enc(x))

def fit_ae(x, train, binary, seed, epochs=65):
    torch.manual_seed(seed)
    m=AE(x.shape[1],binary)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-4)
    tx=torch.from_numpy(x[train])
    for e in range(epochs):
        for ids in torch.randperm(len(tx)).split(128):
            y=tx[ids]; out=m(y)
            loss=F.binary_cross_entropy_with_logits(out,y) if binary else F.mse_loss(out,y)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    for param in m.parameters(): param.requires_grad_(False)
    with torch.no_grad():
        z=m.enc(torch.from_numpy(x)).numpy()
        rec=m(tx)
        train_rec=(F.binary_cross_entropy_with_logits(rec,tx) if binary else F.mse_loss(rec,tx)).item()
    mean=z[train].mean(0); std=np.maximum(z[train].std(0),1e-4)
    return m, (z-mean)/std, mean, std, train_rec

class Flow(nn.Module):
    """One velocity branch per modality, 4 latent tokens with width 24.
    Each branch sees time, control context and perturbation label.
    """
    def __init__(self,mode,cond_dim, width=24,tokens=4):
        super().__init__()
        self.mode=mode; self.width=width; self.tokens=tokens
        h=width*tokens
        self.in_r=nn.Sequential(nn.Linear(D+cond_dim+3,h),nn.SiLU(),nn.Linear(h,h))
        self.in_a=nn.Sequential(nn.Linear(D+cond_dim+3,h),nn.SiLU(),nn.Linear(h,h))
        if mode in ("Cross-attention","Attention independent"):
            self.r_from_a=nn.MultiheadAttention(width,4,batch_first=True)
            self.a_from_r=nn.MultiheadAttention(width,4,batch_first=True)
            self.normr=nn.LayerNorm(width); self.norma=nn.LayerNorm(width)
        elif mode in ("Concat","Concat independent"):
            self.mix_r=nn.Linear(2*h,h); self.mix_a=nn.Linear(2*h,h)
        self.out_r=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,D))
        self.out_a=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,D))
    def forward(self,r,a,t,cond):
        tfeat=torch.cat((t,torch.sin(torch.pi*t),torch.cos(torch.pi*t)),1)
        inp=torch.cat((tfeat,cond),1)
        hr=self.in_r(torch.cat((r,inp),1)); ha=self.in_a(torch.cat((a,inp),1))
        if self.mode in ("Cross-attention","Attention independent"):
            rt=hr.reshape(-1,self.tokens,self.width); at=ha.reshape(-1,self.tokens,self.width)
            rmessage=self.r_from_a(rt,at,at,need_weights=False)[0]
            amessage=self.a_from_r(at,rt,rt,need_weights=False)[0]
            hr=self.normr(rt+rmessage).flatten(1); ha=self.norma(at+amessage).flatten(1)
        elif self.mode in ("Concat","Concat independent"):
            h=torch.cat((hr,ha),1)
            hr=hr+F.silu(self.mix_r(h)); ha=ha+F.silu(self.mix_a(h))
        return self.out_r(hr),self.out_a(ha)

def noise(n, mode, generator=None, rho=None):
    """Shared-source methods deliberately use the SAME Gaussian vector for both modalities."""
    r=torch.randn(n,D,generator=generator)
    if rho is not None:
        if not 0 <= rho <= 1: raise ValueError("rho must be in [0,1]")
        if rho == 1: return r,r.clone()
        epsilon=torch.randn(n,D,generator=generator)
        return r,rho*r+(1-rho**2)**.5*epsilon
    a=torch.randn(n,D,generator=generator) if mode in ("Independent","Concat independent","Attention independent") else r.clone()
    return r,a

def fit_flow(zr,za,cond,mode,seed,epochs,rho=None):
    torch.manual_seed(seed)
    m=Flow(mode,cond.shape[1]); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    zr,za,cond=map(lambda x: torch.as_tensor(x,dtype=torch.float32),(zr,za,cond))
    history=[]
    for epoch in range(epochs):
        losses=[]
        for ids in torch.randperm(len(zr)).split(128):
            r1,a1=zr[ids],za[ids]; r0,a0=noise(len(ids),mode,rho=rho)
            t=torch.rand(len(ids),1)
            rt=(1-t)*r0+t*r1; at=(1-t)*a0+t*a1
            vr,va=m(rt,at,t,cond[ids])
            loss=F.mse_loss(vr,r1-r0)+F.mse_loss(va,a1-a0)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.); opt.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
    return m.eval(),history

@torch.no_grad()
def generate(m,cond,mode,ae_r,ae_a,n,seed,steps=64,rho=None):
    gen=torch.Generator().manual_seed(seed)
    r,a=noise(n,mode,gen,rho=rho); c=torch.from_numpy(np.repeat(cond[None],n,axis=0)).float()
    # Heun integration: evaluate both modalities using the same joint state each step.
    dt=1/steps
    for i in range(steps):
        t=torch.full((n,1),i*dt); t2=t+dt
        vr,va=m(r,a,t,c)
        wr,wa=m(r+dt*vr,a+dt*va,t2,c)
        r=r+dt*(vr+wr)/2; a=a+dt*(va+wa)/2
    rm,mu_r,sd_r=ae_r; am,mu_a,sd_a=ae_a
    rhat=rm.dec(r*torch.from_numpy(sd_r)+torch.from_numpy(mu_r)).clamp(min=0).numpy()
    ap=am.dec(a*torch.from_numpy(sd_a)+torch.from_numpy(mu_a)).sigmoid()
    ahat=torch.bernoulli(ap,generator=gen).numpy()
    return rhat,ahat

def corr(x,y):
    if np.std(x)<1e-12 or np.std(y)<1e-12: return np.nan
    return float(np.corrcoef(x,y)[0,1])

def mmd2(x,y,bw):
    # Nonnegative biased estimator (includes diagonal); same n for all methods.
    k=lambda a,b: np.exp(-cdist(a,b,'sqeuclidean')/(2*bw**2)).mean()
    return max(0.,float(k(x,x)+k(y,y)-2*k(x,y)))

def cross_cov(r,a):
    return (r-r.mean(0)).T@(a-a.mean(0))/(len(r)-1)

def run(args):
    torch.set_num_threads(args.threads)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    R,A,C,P=simulate(n_per_group=args.n)
    np.savez_compressed(out/'simulated_data.npz', rna=R,atac=A,cell_type=C,perturbation=P)
    metrics=[]; traces=[]; ae_rows=[]; param_rows=[]; start=time.time()
    for hold in args.holdouts:
        train=C!=hold
        control=(C==hold)&(P==0)
        # Fit scaling and MMD bandwidth on training cells only.
        mr,ma=R[train].mean(0),A[train].mean(0)
        sr,sa=np.maximum(R[train].std(0),.1),np.maximum(A[train].std(0),.1)
        rng=np.random.default_rng(2470+hold); ids=rng.choice(np.flatnonzero(train),min(500,train.sum()),replace=False)
        def scale(r,a): return (r-mr)/sr,(a-ma)/sa
        xr,xa=scale(R[ids],A[ids]); bw_r=np.median(pdist(xr)); bw_a=np.median(pdist(xa))
        bw_joint=np.median(pdist(np.c_[xr,xa]))
        for seed in args.seeds:
            er,zr,mur,sdr,rr=fit_ae(R,train,False,seed,args.ae_epochs)
            ea,za,mua,sda,ra=fit_ae(A,train,True,seed+17,args.ae_epochs)
            ae_rows.append(dict(holdout=hold,seed=seed,rna_train_mse=rr,atac_train_bce=ra))
            # Average latent control states only, including held-out controls at inference.
            ctx=np.array([np.r_[zr[(C==c)&(P==0)].mean(0),za[(C==c)&(P==0)].mean(0)] for c in range(6)],dtype=np.float32)
            conditions=np.c_[ctx[C],np.eye(4,dtype='float32')[P]].astype('float32')
            for mode in args.methods:
                if mode!="Control":
                    # Reset model/noise RNG for each ablation. All have identical AEs and training set.
                    model,history=fit_flow(zr[train],za[train],conditions[train],mode,seed+123,args.epochs)
                    param_rows.append(dict(holdout=hold,seed=seed,method=mode,parameters=sum(p.numel() for p in model.parameters())))
                    traces.extend(dict(holdout=hold,seed=seed,method=mode,epoch=i+1,loss=v) for i,v in enumerate(history))
                for p in (1,2,3):
                    test=(C==hold)&(P==p); n=int(test.sum())
                    if mode=="Control":
                        pred_r,pred_a=R[control].copy(),A[control].copy()
                    else:
                        cond=np.r_[ctx[hold],np.eye(4,dtype='float32')[p]].astype('float32')
                        pred_r,pred_a=generate(model,cond,mode,(er,mur,sdr),(ea,mua,sda),n,seed*1000+hold*10+p)
                    true_r,true_a=R[test],A[test]
                    dr,da=true_r.mean(0)-R[control].mean(0),true_a.mean(0)-A[control].mean(0)
                    pr,pa=pred_r.mean(0)-R[control].mean(0),pred_a.mean(0)-A[control].mean(0)
                    tr,ta=scale(true_r,true_a); qr,qa=scale(pred_r,pred_a)
                    row=dict(holdout=hold,seed=seed,perturbation=p,method=mode,
                             rna_delta_pcc=corr(dr,pr),atac_delta_pcc=corr(da,pa),
                             rna_delta_mse=float(np.mean((dr-pr)**2)),atac_delta_mse=float(np.mean((da-pa)**2)),
                             rna_mmd2=mmd2(tr,qr,bw_r),atac_mmd2=mmd2(ta,qa,bw_a),
                             joint_mmd2=mmd2(np.c_[tr,ta],np.c_[qr,qa],bw_joint),
                             cross_cov_rmse=float(np.sqrt(np.mean((cross_cov(tr,ta)-cross_cov(qr,qa))**2))))
                    metrics.append(row)
                    if hold==args.holdouts[0] and seed==args.seeds[0] and p==1:
                        np.savez_compressed(out/f'example_{mode.lower().replace(" ","_").replace("-","_")}.npz',
                                            true_r=true_r,true_a=true_a,pred_r=pred_r,pred_a=pred_a,
                                            control_r=R[control],control_a=A[control],mr=mr,ma=ma,sr=sr,sa=sa)
                print(f'Holdout {hold}, seed {seed}, {mode}: elapsed {time.time()-start:.1f}s',flush=True)
                pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
                pd.DataFrame(traces).to_csv(out/'training_loss.csv',index=False)
    pd.DataFrame(ae_rows).to_csv(out/'autoencoder_loss.csv',index=False)
    pd.DataFrame(param_rows).to_csv(out/'parameter_counts.csv',index=False)
    df=pd.DataFrame(metrics)
    # Average perturbations within a fold/seed first, then summarize across fold/seed units.
    runs=df.groupby(['method','holdout','seed'],sort=False).mean(numeric_only=True).drop(columns='perturbation')
    summary=runs.groupby('method',sort=False).agg(['mean','std'])
    summary.to_csv(out/'summary.csv')
    meta=vars(args)|dict(n_cells=len(R),rna_features=R.shape[1],atac_features=A.shape[1],
                         atac_nonzero=float(A.mean()),torch_version=torch.__version__,python=platform.python_version(),
                         elapsed_seconds=time.time()-start,simulation_seed=2470)
    (out/'config.json').write_text(json.dumps(meta,indent=2))
    print(summary.round(4).to_string(),flush=True)
    print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='results')
    parser.add_argument('--n',type=int,default=200)
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--ae-epochs',type=int,default=65)
    parser.add_argument('--seeds',type=int,nargs='+',default=[11,29,47])
    parser.add_argument('--holdouts',type=int,nargs='+',default=[2,4])
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--methods',nargs='+',default=['Control']+list(METHODS),choices=['Control']+list(METHODS))
    run(parser.parse_args())
