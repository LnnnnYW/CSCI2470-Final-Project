"""Combine completed runs and create all result figures/tables."""
import argparse, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from run_experiment import cross_cov
COLORS={'Control':'#8d969f','Independent':'#426f9c',
        'Shared source':'#c38a39','Concat independent':'#426f9c','Concat':'#c38a39',
        'Attention independent':'#426f9c','Cross-attention':'#c38a39'}
ORDER=['Independent','Shared source','Concat independent','Concat','Attention independent','Cross-attention']
SHORT={'Independent':'None, indep.','Shared source':'None, shared','Concat independent':'Concat, indep.',
       'Concat':'Concat, shared','Attention independent':'Attention, indep.','Cross-attention':'Attention, shared',
       'Control':'Control only'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':160,
                     'axes.labelcolor':'#243548','text.color':'#243548','axes.edgecolor':'#8794a0'})
def load(paths,out):
    out.mkdir(parents=True,exist_ok=True)
    dfs=[]
    for p in paths:
        x=Path(p); dfs.append(pd.read_csv(x/'metrics.csv'))
        for f in x.glob('example_*.npz'): shutil.copy2(f,out/f.name)
    df=pd.concat(dfs,ignore_index=True)
    keys=['method','holdout','seed','perturbation']
    assert not df.duplicated(keys).any()
    runs=df.groupby(keys[:-1],sort=False).mean(numeric_only=True).drop(columns=[keys[-1]],errors='ignore')
    order=['Control']+ORDER
    summary=runs.groupby('method').agg(['mean','std']).reindex(order)
    df.to_csv(out/'metrics.csv',index=False); runs.to_csv(out/'run_means.csv')
    summary.to_csv(out/'summary.csv')
    for file in ['training_loss.csv','parameter_counts.csv','autoencoder_loss.csv']:
        files=[Path(p)/file for p in paths if (Path(p)/file).exists()]
        if files: pd.concat([pd.read_csv(f) for f in files]).drop_duplicates().to_csv(out/file,index=False)
    for name in ['simulated_data.npz']:
        f=Path(paths[0])/name
        if f.exists(): shutil.copy2(f,out/name)
    configs=[json.loads((Path(p)/'config.json').read_text()) for p in paths]
    (out/'configs.json').write_text(json.dumps(configs,indent=2))
    return df,runs,summary,order
def plot_bars(runs,summary,order,metrics,titles,outfile):
    fig,axs=plt.subplots(1,len(metrics),figsize=(12.4,4.7),sharey=True)
    y=np.arange(len(order))
    for ax,col,title in zip(axs,metrics,titles):
        for i,m in enumerate(order):
            vals=runs.loc[m,col].dropna().values
            if len(vals)==0:
                ax.text(.015,i,'N/A',va='center',color='#657484',transform=ax.get_yaxis_transform())
                continue
            mean=vals.mean(); sd=vals.std(ddof=1) if len(vals)>1 else 0
            ax.barh(i,mean,color=COLORS[m],alpha=.8,height=.60)
            ax.errorbar(mean,i,xerr=sd,fmt='none',ecolor='#243548',capsize=3,lw=1)
            ax.scatter(vals,np.full(len(vals),i),s=13,facecolors='white',edgecolors='#243548',lw=.6,zorder=4)
        ax.set_title(title,fontsize=11); ax.grid(axis='x',alpha=.15); ax.set_axisbelow(True)
        ax.set_yticks(y); ax.set_yticklabels([SHORT[m] for m in order]); ax.invert_yaxis() if ax is axs[0] else None
    fig.subplots_adjust(left=.18,right=.99,bottom=.1,top=.88,wspace=.26)
    fig.savefig(outfile,bbox_inches='tight'); plt.close(fig)
def plot_qual(out):
    names=['independent','attention_independent','cross_attention']
    ex=[np.load(out/f'example_{m}.npz') for m in names]
    base=ex[0]; true=np.c_[(base['true_r']-base['mr'])/base['sr'],(base['true_a']-base['ma'])/base['sa']]
    # The projection is fit to held-out synthetic profiles only for visualization, never training.
    pca=PCA(n_components=2).fit(true); t=pca.transform(true)
    fig,axs=plt.subplots(2,3,figsize=(10.8,6.4))
    cov=cross_cov((base['true_r']-base['mr'])/base['sr'],(base['true_a']-base['ma'])/base['sa']).ravel()
    # Fixed limits across projection panels and covariance panels.
    predicted=[]; covs=[]
    for d in ex:
        r=(d['pred_r']-d['mr'])/d['sr']; a=(d['pred_a']-d['ma'])/d['sa']
        predicted.append(pca.transform(np.c_[r,a])); covs.append(cross_cov(r,a).ravel())
    stack=np.vstack([t]+predicted); xlim=(stack[:,0].min()-1,stack[:,0].max()+1); ylim=(stack[:,1].min()-1,stack[:,1].max()+1)
    lim=max(np.abs(np.concatenate([cov]+covs)).max(),.2)
    for i,(z,c,name) in enumerate(zip(predicted,covs,['No coupling, indep.','Attention, indep.','Attention, shared'])):
        ax=axs[0,i]; ax.scatter(t[:,0],t[:,1],s=14,c='#a1aab4',alpha=.55,label='Observed'); ax.scatter(z[:,0],z[:,1],s=12,c='#26658f',alpha=.55,label='Generated')
        ax.set(xlim=xlim,ylim=ylim,xlabel='PC 1',ylabel='PC 2'); ax.set_title(name)
        if i==0: ax.legend(frameon=False,loc='best',fontsize=8)
        ax=axs[1,i]; ax.hexbin(cov,c,gridsize=30,mincnt=1,cmap='Blues',bins='log',extent=(-lim,lim,-lim,lim))
        ax.plot([-lim,lim],[-lim,lim],color='#c38a39',lw=1.4,ls='--')
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel='Observed cross-covariance',ylabel='Generated cross-covariance')
    fig.tight_layout(); fig.savefig(out/'qualitative.png',bbox_inches='tight'); plt.close(fig)
def plot_loss(out,order):
    d=pd.read_csv(out/'training_loss.csv')
    fig,ax=plt.subplots(figsize=(6.5,3.5))
    for m in order:
        sub=d[d.method==m]
        if sub.empty:continue
        x=sub.groupby('epoch').loss.mean()
        ax.plot(x.index,x.values,label=SHORT[m],lw=1.6,color=COLORS[m],ls={'Independent':'-','Shared source':'-','Concat independent':'--','Concat':'--','Attention independent':':','Cross-attention':':'}[m])
    ax.set(xlabel='Epoch',ylabel='Summed velocity MSE'); ax.grid(alpha=.15); ax.legend(ncol=2,fontsize=8,frameon=False)
    fig.tight_layout(); fig.savefig(out/'training_loss.png',bbox_inches='tight'); plt.close(fig)
def run():
    p=argparse.ArgumentParser();p.add_argument('--sim',nargs='+',default=['results']);p.add_argument('--out',default='outputs'); a=p.parse_args()
    root=Path(a.out); summaries={}
    for task,paths in [('simulation',a.sim)]:
        out=root/task; df,runs,summ,order=load(paths,out)
        print(task); print(summ.round(4).to_string())
        cols=['rna_delta_pcc','atac_delta_pcc','joint_mmd2','cross_cov_rmse']
        labels=['RNA delta PCC (higher)','ATAC delta PCC (higher)','Joint MMD² (lower)','Cross-cov. RMSE (lower)']
        plot_bars(runs,summ,order,cols,labels,out/'comparison.png')
        plot_qual(out); plot_loss(out,order)
        summaries[task]={m:{col:{'mean':None if pd.isna(summ.loc[m,(col,'mean')]) else float(summ.loc[m,(col,'mean')]),'sd':None if pd.isna(summ.loc[m,(col,'std')]) else float(summ.loc[m,(col,'std')])} for col in summ.columns.levels[0]} for m in order}
    (root/'summary.json').write_text(json.dumps(summaries,indent=2))
if __name__=='__main__':run()
