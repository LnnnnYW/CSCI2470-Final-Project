"""Aggregate the strengthened 6,000-cell measured-data benchmark; merge into final summary."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from run_experiment import cross_cov
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'axes.labelcolor':'#243548','text.color':'#243548','axes.edgecolor':'#8794a0'})
METRICS=['rna_pcc','atac_pcc','joint_mmd2','cross_cov_rmse']
ALL=['rna_pcc','atac_pcc','rna_mean_mse','atac_mean_mse','rna_mmd2','atac_mmd2','joint_mmd2','cross_cov_rmse','cov_pcc','cov_norm_ratio']
TITLES=['RNA mean PCC ↑','ATAC mean PCC ↑','Joint MMD² ↓','Cross-cov. RMSE ↓']
ORDER=['Paired resample','Shuffled resample','Conditional MLP','Independent','Shared source','Concat independent','Concat','Attention independent','Cross-attention']
SHORT=['Paired resample','Shuffled resample','Conditional MLP','None, indep.','None, shared','Concat, indep.','Concat, shared','Attention, indep.','Attention, shared']
BLUE='#286E98';OCHRE='#C4873B';GRAY='#8996A2'
def aggregate(data,keys):
    runs=data.groupby(keys+['seed'])[ALL].mean().reset_index()
    summary=runs.groupby(keys)[ALL].agg(['mean','std'])
    recs=[]
    for key,row in summary.iterrows():
        if not isinstance(key,tuple):key=(key,)
        r=dict(zip(keys,key))
        for m in ALL:
            r[m]={'mean':None if pd.isna(row[m,'mean']) else float(row[m,'mean']),'sd':None if pd.isna(row[m,'std']) else float(row[m,'std'])}
        recs.append(r)
    return runs,summary,recs
def bars(runs,cols,titles,path):
    fig,axs=plt.subplots(1,len(cols),figsize=(12.4 if len(cols)==4 else 9.6,5.1),sharey=True)
    for ax,metric,title in zip(axs,cols,titles):
        for i,method in enumerate(ORDER):
            vals=runs.loc[runs.method==method,metric].to_numpy()
            c=GRAY if i<3 else BLUE if i%2 else OCHRE
            ax.barh(i,vals.mean(),height=.58,color=c,alpha=.8)
            ax.errorbar(vals.mean(),i,xerr=vals.std(ddof=1),fmt='none',ecolor='#243548',capsize=3)
            ax.scatter(vals,np.full(len(vals),i),s=15,facecolors='white',edgecolors='#243548',lw=.6,zorder=3)
        ax.set_title(title,loc='left',fontsize=10,fontweight='bold')
        ax.set_yticks(range(len(ORDER)),SHORT);ax.grid(axis='x',alpha=.15)
    axs[0].invert_yaxis();fig.subplots_adjust(left=.19,right=.99,bottom=.1,top=.91,wspace=.33)
    fig.savefig(path,bbox_inches='tight');plt.close(fig)
def lineplots(runs,x,groups,labels,xlabel,path):
    fig,axs=plt.subplots(2,2,figsize=(9.5,5.9))
    for ax,metric,title in zip(axs.ravel(),METRICS,TITLES):
        for i,(g,label) in enumerate(zip(groups,labels)):
            subset=runs[runs.method==g];a=subset.groupby(x)[metric].agg(['mean','std']);color=[BLUE,OCHRE][i]
            ax.errorbar(a.index,a['mean'],yerr=a['std'],label=label,color=color,marker='o',lw=1.8,capsize=3)
            ax.scatter(subset[x],subset[metric],s=15,color=color,alpha=.25)
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11);ax.set_xlabel(xlabel);ax.set_xticks(sorted(runs[x].unique()));ax.grid(axis='y',alpha=.2)
    if len(groups)>1:fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.995),ncol=2,frameon=False)
    fig.tight_layout(rect=[0,0,1,.94] if len(groups)>1 else None)
    fig.savefig(path,bbox_inches='tight');plt.close(fig)
def dim_size_plot(dim,size,path):
    fig,axs=plt.subplots(2,4,figsize=(13.2,5.7))
    for i,(runs,x,xlab) in enumerate([(dim,'latent_dim','Latent dimension'),(size,'n_train','Training cells')]):
        for ax,metric,title in zip(axs[i],METRICS,TITLES):
            a=runs.groupby(x)[metric].agg(['mean','std'])
            ax.errorbar(a.index,a['mean'],yerr=a['std'],color=BLUE,marker='o',lw=1.8,capsize=3)
            ax.scatter(runs[x],runs[metric],s=12,color=BLUE,alpha=.3)
            ax.set_title(title,loc='left',fontweight='bold',fontsize=10);ax.set_xlabel(xlab);ax.set_xticks(a.index);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(path,bbox_inches='tight');plt.close(fig)
def qualitative(out):
    names=['paired_resample','shuffled_resample','concat_independent']
    labels=['Paired resample','Shuffled resample','Concat flow, independent']
    ex=[np.load(out/f'example_{m}.npz') for m in names]
    base=ex[0];r=(base['true_r']-base['mr'])/base['sr'];a=(base['true_a']-base['ma'])/base['sa'];obs=np.c_[r,a]
    pc=PCA(n_components=2).fit(obs);op=pc.transform(obs);oc=cross_cov(r,a).ravel()
    preds=[];covs=[]
    for x in ex:
        r=(x['pred_r']-x['mr'])/x['sr'];a=(x['pred_a']-x['ma'])/x['sa'];preds.append(pc.transform(np.c_[r,a]));covs.append(cross_cov(r,a).ravel())
    stack=np.vstack([op]+preds);xl=(stack[:,0].min()-1,stack[:,0].max()+1);yl=(stack[:,1].min()-1,stack[:,1].max()+1);lim=max(np.abs(np.concatenate([oc]+covs)).max(),.2)
    fig,axs=plt.subplots(2,3,figsize=(10.8,6.4))
    for i,(label,opred,cov) in enumerate(zip(labels,preds,covs)):
        ax=axs[0,i];ax.scatter(op[:,0],op[:,1],s=10,c='#a6acb3',alpha=.45,label='Observed');ax.scatter(opred[:,0],opred[:,1],s=10,c=BLUE,alpha=.44,label='Generated')
        ax.set(xlabel='PC 1',ylabel='PC 2',xlim=xl,ylim=yl);ax.set_title(label,fontweight='bold',fontsize=10)
        if i==0:ax.legend(frameon=False,fontsize=8)
        ax=axs[1,i];ax.hexbin(oc,cov,gridsize=32,mincnt=1,cmap='Blues',bins='log',extent=(-lim,lim,-lim,lim));ax.plot([-lim,lim],[-lim,lim],color=OCHRE,ls='--',lw=1.3)
        ax.set(xlabel='Observed cross-covariance',ylabel='Generated cross-covariance',xlim=(-lim,lim),ylim=(-lim,lim))
    fig.tight_layout();fig.savefig(out/'qualitative.png',bbox_inches='tight');plt.close(fig)
def main():
    p=argparse.ArgumentParser();p.add_argument('--real',default='real');p.add_argument('--out',default='outputs');a=p.parse_args();work=Path(a.real);base=Path(a.out);out=base/'pbmc';out.mkdir(parents=True,exist_ok=True)
    paths=[work/f's{s}' for s in (11,29,47)]
    assert all((x/'config.json').exists() for x in paths),'Runs incomplete'
    raw=pd.concat([pd.read_csv(x/'metrics.csv') for x in paths],ignore_index=True)
    assert len(raw)==228 and raw.groupby('seed').size().eq(76).all()
    assert not raw.duplicated(['study','method','rho','latent_dim','n_train','seed','cluster']).any()
    raw.to_csv(out/'metrics.csv',index=False)
    for f in ['training_loss','autoencoder_loss','parameters']:
        pd.concat([pd.read_csv(x/f'{f}.csv') for x in paths],ignore_index=True).to_csv(out/f'{f}.csv',index=False)
    for x in paths:
        for f in x.glob('example_*.npz'):shutil.copy2(f,out/f.name)
    for f in ('pbmc_subset.npz','pbmc_subset.json'):shutil.copy2(work/f,out/f)
    (out/'configs.json').write_text(json.dumps([json.loads((x/'config.json').read_text()) for x in paths],indent=2))
    primary=raw[raw.study=='main'];baseline=raw[raw.study=='baseline'];main_data=pd.concat([primary,baseline],ignore_index=True)
    # Reuse the primary endpoints/default settings rather than counting duplicate models as fits.
    groups={'main':(main_data,['method'])}
    cor=raw[raw.study=='correlation'].copy()
    ep=primary[primary.method.isin(['Concat independent','Concat','Attention independent','Cross-attention'])].copy()
    ep.method=ep.method.replace({'Concat':'Concat independent','Cross-attention':'Attention independent'})
    groups['correlation']=(pd.concat([cor,ep],ignore_index=True),['method','rho'])
    default=primary[primary.method=='Concat independent'].copy()
    groups['dimension']=(pd.concat([raw[raw.study=='dimension'],default],ignore_index=True),['method','latent_dim'])
    groups['sample_size']=(pd.concat([raw[raw.study=='sample_size'],default],ignore_index=True),['method','n_train'])
    result={};runs={}
    for study,(data,keys) in groups.items():
        rr,summary,recs=aggregate(data,keys);runs[study]=rr;result[study]=recs
        rr.to_csv(out/f'{study}_runs.csv',index=False);summary.to_csv(out/f'{study}_summary.csv')
        print(study);print(summary.loc[:,METRICS+['cov_pcc','cov_norm_ratio']].round(4).to_string())
    # Verify exact marginals of paired and shuffled references on all seed/cluster comparisons.
    aa=baseline[baseline.method=='Paired resample'].sort_values(['seed','cluster'])
    bb=baseline[baseline.method=='Shuffled resample'].sort_values(['seed','cluster'])
    assert np.allclose(aa[['rna_pcc','atac_pcc','rna_mmd2','atac_mmd2']].to_numpy(),bb[['rna_pcc','atac_pcc','rna_mmd2','atac_mmd2']].to_numpy(),atol=1e-6)
    bars(runs['main'],METRICS,TITLES,out/'comparison.png')
    bars(runs['main'],['cov_pcc','cov_norm_ratio'],['Covariance entry PCC ↑','Covariance norm ratio (target=1)'],out/'covariance.png')
    lineplots(runs['correlation'],'rho',['Concat independent','Attention independent'],['Concatenation','Cross-attention'],'Noise correlation (rho)',out/'correlation.png')
    dim_size_plot(runs['dimension'],runs['sample_size'],out/'dim_size.png')
    qualitative(out)
    summary=json.loads((base/'summary.json').read_text());summary['pbmc']=result;summary['pbmc_data']=json.loads((out/'pbmc_subset.json').read_text())
    (base/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
