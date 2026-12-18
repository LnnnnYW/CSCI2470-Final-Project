"""Assemble completed synthetic runs and plot the prespecified sensitivity comparisons."""
from pathlib import Path
import argparse,json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['rna_delta_pcc','atac_delta_pcc','joint_mmd2','cross_cov_rmse']
TITLES=['RNA response PCC ↑','ATAC response PCC ↑','Joint MMD² ↓','Cross-covariance RMSE ↓']
ALL_METRICS=['rna_delta_pcc','atac_delta_pcc','rna_delta_mse','atac_delta_mse','rna_mmd2','atac_mmd2','joint_mmd2','cross_cov_rmse']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'axes.labelcolor':'#243548','text.color':'#243548','axes.edgecolor':'#8794a0'})
COLORS=['#226891','#AE793C','#657584']
def append_primary(d,primary):
    selected=[]
    def take(method,study,label,rho,d,n):
        z=primary[primary.method==method].copy()
        z['study']=study;z['method']=label;z['rho']=rho;z['latent_dim']=d;z['n_per_group']=n
        selected.append(z)
    for mode,shared in [('Concat independent','Concat'),('Attention independent','Cross-attention')]:
        take(mode,'correlation',mode,0.,16,200)
        take(shared,'correlation',mode,1.,16,200)
    take('Concat independent','dimension','Concat independent',0.,16,200)
    take('Concat independent','sample_size','Concat independent',0.,16,200)
    for m in ['Control','Independent','Concat independent','Attention independent']:
        take(m,'baseline',m,-1 if m=='Control' else 0,16,200)
    return pd.concat([d]+selected,ignore_index=True)
def summarize(d,keys):
    runs=d.groupby(keys+['holdout','seed'],dropna=False)[ALL_METRICS].mean().reset_index()
    summary=runs.groupby(keys,dropna=False)[ALL_METRICS].agg(['mean','std'])
    return runs,summary
def plot_sens(runs,x,groups,labels,xlabel,path):
    fig,axs=plt.subplots(2,2,figsize=(9.4,5.9))
    for ax,metric,title in zip(axs.ravel(),METRICS,TITLES):
        for i,(g,label) in enumerate(zip(groups,labels)):
            z=runs[runs.method==g]
            q=z.groupby(x)[metric].agg(['mean','std'])
            ax.errorbar(q.index,q['mean'],yerr=q['std'],label=label,color=COLORS[i],marker='o',lw=2,capsize=3)
            # Small translucent points represent individual fold/seed means.
            ax.scatter(z[x],z[metric],s=12,color=COLORS[i],alpha=.25,zorder=2)
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
        ax.set_xlabel(xlabel);ax.set_xticks(sorted(runs[x].unique()));ax.grid(axis='y',alpha=.2)
    if len(groups)>1: fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.995),ncol=2,frameon=False)
    fig.tight_layout(rect=[0,0,1,.94] if len(groups)>1 else None)
    fig.savefig(path,bbox_inches='tight');plt.close(fig)
def plot_baselines(runs,path):
    order=['Control','Nearest context resample','Conditional MLP','Independent','Concat independent','Attention independent']
    short=['No change','Nearest context','Conditional MLP','Independent flow','Concat flow','Attention flow']
    fig,axs=plt.subplots(1,4,figsize=(12.4,4.4),sharey=True)
    for ax,m,t in zip(axs,METRICS,TITLES):
        for i,method in enumerate(order):
            v=runs[runs.method==method][m].dropna()
            if len(v)==0: ax.text(.015,i,'N/A',va='center',transform=ax.get_yaxis_transform());continue
            color=COLORS[2] if i<3 else COLORS[0]
            ax.barh(i,v.mean(),color=color,alpha=.8,height=.58)
            ax.errorbar(v.mean(),i,xerr=v.std(),color='#243548',fmt='none',capsize=3)
            ax.scatter(v,np.full(len(v),i),s=14,facecolors='white',edgecolors='#243548',lw=.6,zorder=5)
        ax.set_title(t,fontsize=10,fontweight='bold');ax.set_yticks(range(len(order)),short);ax.grid(axis='x',alpha=.15)
    axs[0].invert_yaxis()
    fig.subplots_adjust(left=.19,right=.99,top=.9,bottom=.11,wspace=.32);fig.savefig(path,bbox_inches='tight');plt.close(fig)
def main():
    p=argparse.ArgumentParser();p.add_argument('--extended',default='extended');p.add_argument('--out',default='outputs');p.add_argument('--edge',default='edge');a=p.parse_args();base=Path(a.out);out=base/'extension';out.mkdir(parents=True,exist_ok=True)
    workers=sorted(Path(a.extended).glob('h*_s*'));workers=[p for p in workers if p.is_dir()]
    assert len(workers)==6 and all((p/'config.json').exists() for p in workers),'Run all six jobs before summarization'
    raw=pd.concat([pd.read_csv(x/'metrics.csv') for x in workers],ignore_index=True)
    assert len(raw)==216 and raw.groupby(['holdout','seed']).size().eq(36).all(),raw.shape
    for x in workers:
        for f in x.glob('example_*.npz'):shutil.copy2(f,out/f.name)
    raw.to_csv(out/'new_metrics.csv',index=False)
    for f in ['ae','loss','parameters']:
        pd.concat([pd.read_csv(x/f'{f}.csv') for x in workers],ignore_index=True).to_csv(out/f'{f}.csv',index=False)
    (out/'configs.json').write_text(json.dumps([json.loads((x/'config.json').read_text()) for x in workers],indent=2))
    primary=pd.read_csv(base/'simulation'/'metrics.csv')
    assert len(primary)==126
    d=append_primary(raw,primary)
    d.to_csv(out/'all_comparison_metrics.csv',index=False)
    specs={'baseline':['method'],'correlation':['method','rho'],'dimension':['method','latent_dim'],'sample_size':['method','n_per_group']}
    result={}
    for study,keys in specs.items():
        sub=d[d.study==study].copy()
        runs,summary=summarize(sub,keys)
        runs.to_csv(out/f'{study}_runs.csv',index=False)
        summary.to_csv(out/f'{study}_summary.csv');records=[]
        for key,row in summary.iterrows():
            if not isinstance(key,tuple):key=(key,)
            r=dict(zip(keys,key))
            for m in ALL_METRICS:
                r[m]={'mean':None if pd.isna(row[m,'mean']) else float(row[m,'mean']),
                      'sd':None if pd.isna(row[m,'std']) else float(row[m,'std'])}
            records.append(r)
        result[study]=records
        print(study);print(summary.loc[:,METRICS].round(4).to_string())
        if study=='baseline':plot_baselines(runs,out/'baseline.png')
        elif study=='correlation':plot_sens(runs,'rho',['Concat independent','Attention independent'],['Concatenation','Cross-attention'],'Noise correlation (rho)',out/'correlation.png')
        elif study=='dimension':plot_sens(runs,'latent_dim',['Concat independent'],['Concatenation'],'Latent dimensions per modality',out/'dimension.png')
        else:plot_sens(runs,'n_per_group',['Concat independent'],['Concatenation'],'Training cells per context/condition',out/'sample_size.png')
    main_runs=primary.groupby(['method','holdout','seed'])[ALL_METRICS].mean()
    main_summary=main_runs.groupby('method').agg(['mean','std'])
    order=['Control','Independent','Shared source','Concat independent','Concat','Attention independent','Cross-attention']
    result['factorial']={m:{k:{'mean':None if pd.isna(main_summary.loc[m,(k,'mean')]) else float(main_summary.loc[m,(k,'mean')]),'sd':None if pd.isna(main_summary.loc[m,(k,'std')]) else float(main_summary.loc[m,(k,'std')])} for k in ALL_METRICS} for m in order}
    edge_paths=[Path(a.edge)/f'h{h}' for h in (0,5)]
    assert all((p/'config.json').exists() for p in edge_paths)
    edge=pd.concat([pd.read_csv(p/'metrics.csv') for p in edge_paths],ignore_index=True)
    assert len(edge)==72
    edge.to_csv(out/'edge_metrics.csv',index=False)
    for filename in ['autoencoder_loss.csv','parameter_counts.csv','training_loss.csv']:
        pd.concat([pd.read_csv(p/filename) for p in edge_paths],ignore_index=True).to_csv(out/f'edge_{filename}',index=False)
    (out/'edge_configs.json').write_text(json.dumps([json.loads((p/'config.json').read_text()) for p in edge_paths],indent=2))
    methods=['Control','Independent','Concat independent','Attention independent']
    inside=primary[primary.method.isin(methods)].copy();inside['context_type']='Interior'
    edge['context_type']='Boundary'
    edge_all=pd.concat([inside,edge],ignore_index=True)
    edge_runs,edge_summary=summarize(edge_all,['method','context_type'])
    edge_runs.to_csv(out/'context_runs.csv',index=False)
    edge_summary.to_csv(out/'context_summary.csv')
    result['context']=[]
    for (method,ct),row in edge_summary.iterrows():
        r=dict(method=method,context_type=ct)
        for m in ALL_METRICS:
            r[m]={'mean':None if pd.isna(row[m,'mean']) else float(row[m,'mean']),
                  'sd':None if pd.isna(row[m,'std']) else float(row[m,'std'])}
        result['context'].append(r)
    print('CONTEXT');print(edge_summary.loc[:,METRICS].round(4).to_string())
    fig,axs=plt.subplots(2,2,figsize=(9.4,5.6))
    short=['No change','Independent','Concat','Attention']
    for ax,metric,title in zip(axs.ravel(),METRICS,TITLES):
        for j,ct in enumerate(['Interior','Boundary']):
            means=[];sds=[]
            for m in methods:
                z=edge_runs[(edge_runs.method==m)&(edge_runs.context_type==ct)][metric].dropna()
                means.append(z.mean());sds.append(z.std())
            ax.bar(np.arange(4)+(j-.5)*.35,means,width=.34,yerr=sds,label=ct,color=COLORS[j],capsize=3,alpha=.8)
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11);ax.set_xticks(range(4),short,rotation=12);ax.grid(axis='y',alpha=.2)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/'context.png',bbox_inches='tight');plt.close(fig)
    (base/'summary.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
