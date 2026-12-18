"""Genomic visualization of the fixed PBMC subset and saved generated profiles.
Re-run from the project root: python plot_genomics.py
The model fits and test partition are unchanged. Feature selection for plots uses
only the training cells, and all generated panels use stored seed-11 samples.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.stats import pearsonr

p=argparse.ArgumentParser()
p.add_argument('--pbmc', default='outputs/pbmc')
p.add_argument('--skip-tsne',action='store_true')
args=p.parse_args()
root=Path(args.pbmc)
out=root/'genomics';out.mkdir(exist_ok=True)
a=np.load(root/'pbmc_subset.npz')
R,A,C,T=a['rna'],a['atac'],a['cluster'],a['train']
genes,peaks=a['genes'].astype(str),a['peaks'].astype(str)
test=~T
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,
                     'figure.dpi':140,'savefig.dpi':240,'font.family':'DejaVu Sans'})
palette=['#377eb8','#e66101','#4daf4a','#984ea3']
names=['Observed','Paired resampling','Shuffled resampling','Concat flow']
files=['example_paired_resample','example_shuffled_resample','example_concat_independent']
samples=[np.load(root/(f+'.npz')) for f in files]
c=int(np.bincount(C[test]).argmax())
D={'Observed':(samples[-1]['true_r'],samples[-1]['true_a'])}
for n,s in zip(names[1:],samples):D[n]=(s['pred_r'],s['pred_a'])
assert np.array_equal(D['Observed'][0],R[test & (C==c)])
assert np.array_equal(D['Observed'][1],A[test & (C==c)])

def save(fig,name):
    fig.savefig(out/(name+'.png'),bbox_inches='tight',pad_inches=.09)
    plt.close(fig)

def scaled(X):
    m=X[T].mean(0);s=np.maximum(X[T].std(0),.1)
    pca=PCA(n_components=15,random_state=2470).fit((X[T]-m)/s)
    return m,s,pca,pca.transform((X-m)/s)
rm,rs,rp,re=scaled(R);am,ast,ap,ae=scaled(A)
rows=[]
def embed_plot(E,ax,title,xlab,ylab):
    order=np.random.default_rng(2470).permutation(len(C))
    for k in range(4):
        ii=order[C[order]==k]
        ax.scatter(E[ii,0],E[ii,1],s=4,alpha=.55,color=palette[k],label=f'Cluster {k}',linewidths=0,rasterized=True)
    ax.set(title=title,xlabel=xlab,ylabel=ylab)
fig,axs=plt.subplots(1,2,figsize=(7.3,3.35),layout='constrained')
embed_plot(re,axs[0],'RNA',f'PC1 ({rp.explained_variance_ratio_[0]*100:.1f}%)',f'PC2 ({rp.explained_variance_ratio_[1]*100:.1f}%)')
embed_plot(ae,axs[1],'ATAC',f'PC1 ({ap.explained_variance_ratio_[0]*100:.1f}%)',f'PC2 ({ap.explained_variance_ratio_[1]*100:.1f}%)')
axs[1].legend(loc='best',markerscale=2,frameon=False)
save(fig,'observed_pca')

# Marker genes: top three differences in training, distinct genes across clusters.
gi=[];pi=[]
for k in range(4):
    mask=T & (C==k); rest=T & (C!=k)
    for X,idx,n in [(R,gi,3),(A,pi,3)]:
        order=np.argsort(X[mask].mean(0)-X[rest].mean(0))[::-1]
        idx.extend([j for j in order if j not in idx][:n])
gmean=np.array([R[test & (C==k)][:,gi].mean(0) for k in range(4)])
gfrac=np.array([(R[test & (C==k)][:,gi]>0).mean(0) for k in range(4)])
amean=np.array([A[test & (C==k)][:,pi].mean(0) for k in range(4)])
fig,ax=plt.subplots(figsize=(7.3,2.8),layout='constrained')
yy,xx=np.indices(gmean.shape)
s=ax.scatter(xx.ravel(),yy.ravel(),c=gmean.ravel(),s=10+155*gfrac.ravel(),cmap='viridis',vmin=0,vmax=max(gmean.ravel()),edgecolor='none')
ax.set_xticks(range(len(gi)),genes[gi],rotation=45,ha='right');ax.set_yticks(range(4),[f'Cluster {k}' for k in range(4)])
ax.set_xlim(-.6,len(gi)-.4);ax.set_ylim(3.6,-.6);ax.set_title('RNA marker patterns in held-out cells')
for j in [2.5,5.5,8.5]:ax.axvline(j,color='.8',lw=.6)
fig.colorbar(s,ax=ax,label='Mean log expression',shrink=.85,pad=.02)
handles=[ax.scatter([],[],s=10+155*f,color='.55',label=f'{int(f*100)}%') for f in [.25,.5,.75,1]]
ax.legend(handles=handles,title='Detected',loc='upper left',bbox_to_anchor=(1.19,1),frameon=False)
save(fig,'marker_dotplot')
fig,ax=plt.subplots(figsize=(7.3,4.1),layout='constrained')
hm=ax.imshow(amean.T,aspect='auto',vmin=0,vmax=1,cmap='magma')
ax.set_xticks(range(4),[f'Cluster {k}' for k in range(4)])
ax.set_yticks(range(len(pi)),peaks[pi],fontsize=8.5)
ax.set_title('Cluster-associated peak accessibility in held-out cells')
for j in [2.5,5.5,8.5]:ax.axhline(j,color='white',lw=.7)
fig.colorbar(hm,ax=ax,label='Fraction accessible',shrink=.85,pad=.03)
save(fig,'peak_heatmap')
pd.DataFrame(gmean,index=[f'cluster_{k}' for k in range(4)],columns=genes[gi]).to_csv(out/'marker_means.csv')
pd.DataFrame(gfrac,index=[f'cluster_{k}' for k in range(4)],columns=genes[gi]).to_csv(out/'marker_detection.csv')
pd.DataFrame(amean,index=[f'cluster_{k}' for k in range(4)],columns=peaks[pi]).to_csv(out/'peak_accessibility.csv')

# PCA computed on training cells; all modalities projected into fixed coordinates.
fig,axs=plt.subplots(2,4,figsize=(9,4.6),layout='constrained',sharex='row',sharey='row')
for i,(m,s,pc,mod) in enumerate([(rm,rs,rp,'RNA'),(am,ast,ap,'ATAC')]):
    for j,(name,(r,at)) in enumerate(D.items()):
        E=pc.transform(((r if i==0 else at)-m)/s)
        axs[i,j].scatter(E[:,0],E[:,1],s=6,c=['#333333','#377eb8','#d95f02','#1b9e77'][j],alpha=.46,linewidths=0)
        axs[i,j].set_xlabel('PC1')
        if i==0:axs[i,j].set_title(name,fontsize=10)
        if j==0:axs[i,j].set_ylabel(mod+' PC2')
save(fig,'generation_pca')

# Marker distributions in the largest cluster. Genes chosen by training enrichment.
gidx=gi[3*c:3*c+3];pidx=pi[3*c:3*c+3]
fig,axs=plt.subplots(2,3,figsize=(8.1,5),layout='constrained')
for j,g in enumerate(gidx):
    ax=axs[0,j]; data=[r[:,g] for r,_ in D.values()]
    parts=ax.violinplot(data,showmedians=True,showextrema=False)
    for v,co in zip(parts['bodies'],['#777777','#377eb8','#d95f02','#1b9e77']):v.set_facecolor(co);v.set_alpha(.7)
    parts['cmedians'].set_color('black')
    ax.set_title(genes[g]);ax.set_xticks([1,2,3,4],['Obs.','Paired','Shuffle','Flow'],rotation=25)
    if j==0:ax.set_ylabel('Log expression')
    for name,values in zip(D,data):rows.append(dict(feature=genes[g],modality='RNA',sample=name,mean=float(values.mean()),detection=float((values>0).mean())))
for j,k in enumerate(pidx):
    ax=axs[1,j];values=[at[:,k].mean() for _,at in D.values()]
    ax.bar(range(4),values,color=['#777777','#377eb8','#d95f02','#1b9e77'],width=.68)
    ax.set_title(peaks[k],fontsize=8.6);ax.set_ylim(0,1);ax.set_xticks(range(4),['Obs.','Paired','Shuffle','Flow'],rotation=25)
    if j==0:ax.set_ylabel('Fraction accessible')
    for name,value in zip(D,values):rows.append(dict(feature=peaks[k],modality='ATAC',sample=name,mean=float(value),detection=float(value)))
save(fig,'marker_generation')
pd.DataFrame(rows).to_csv(out/'marker_generation.csv',index=False)

# Cross-modal correlation heatmap: select genes/peaks by largest absolute
# training correlation in cluster c. No selection from the test outcome.
def crosscorr(x,y):
    x=(x-x.mean(0))/np.maximum(x.std(0),1e-8)
    y=(y-y.mean(0))/np.maximum(y.std(0),1e-8)
    return x.T@y/len(x)
traincorr=crosscorr(R[T & (C==c)],A[T & (C==c)])
# Select eight strongest training pairs with unique genes and peaks, in descending order.
selg=[];selp=[]
for ij in np.argsort(np.abs(traincorr).ravel())[::-1]:
    g,k=np.unravel_index(ij,traincorr.shape)
    if g not in selg and k not in selp:
        selg.append(g);selp.append(k)
    if len(selg)==8:break
fig,axs=plt.subplots(2,2,figsize=(8.5,7.3),layout='constrained',sharex=True,sharey=True)
heat={}
for ax,(name,(r,at)) in zip(axs.ravel(),D.items()):
    cc=crosscorr(r[:,selg],at[:,selp]);heat[name]=cc
lim=max(.15,max(np.abs(cc).max() for cc in heat.values()))
for ax,(name,cc) in zip(axs.ravel(),heat.items()):
    im=ax.imshow(cc,vmin=-lim,vmax=lim,cmap='RdBu_r',aspect='auto')
    ax.set_title(name)
    ax.set_xticks(range(8),peaks[selp],rotation=62,ha='right',fontsize=7)
    ax.set_yticks(range(8),genes[selg],fontsize=9)
fig.colorbar(im,ax=axs.ravel(),label='Within-cluster Pearson r',shrink=.8,pad=.01)
save(fig,'gene_peak_correlation')
for n,x in heat.items():
    pd.DataFrame(x,index=genes[selg],columns=peaks[selp]).to_csv(out/('gene_peak_'+n.lower().replace(' ','_')+'.csv'))
print('cluster',c,'top marker genes',genes[gidx],'peak coords',peaks[pidx])
print('selected genes',genes[selg], 'range',lim)
print('corr observed with',[(n,round(pearsonr(heat['Observed'].ravel(),x.ravel()).statistic,3)) for n,x in heat.items()])
print(pd.DataFrame(rows).round(3).to_string(index=False))
# Per-cell detection/accessibility counts among selected features.
fig,axs=plt.subplots(1,2,figsize=(7.3,3.1),layout='constrained')
for i,(ax,ylabel,fn) in enumerate([(axs[0],'Detected genes out of 128',lambda r,a:(r>0).sum(1)),(axs[1],'Accessible peaks out of 256',lambda r,a:a.sum(1))]):
    vals=[fn(r,a) for r,a in D.values()]
    parts=ax.violinplot(vals,showmedians=True,showextrema=False)
    for v,co in zip(parts['bodies'],['#777777','#377eb8','#d95f02','#1b9e77']):v.set_facecolor(co);v.set_alpha(.7)
    parts['cmedians'].set_color('black')
    ax.set_ylabel(ylabel);ax.set_xticks([1,2,3,4],['Observed','Paired','Shuffled','Flow'],rotation=25)
save(fig,'cell_sparsity')
pd.DataFrame([dict(sample=n,rna_detection=float((r>0).mean()),atac_accessibility=float(a.mean()),mean_genes=float((r>0).sum(1).mean()),mean_peaks=float(a.sum(1).mean())) for n,(r,a) in D.items()]).to_csv(out/'cell_sparsity.csv',index=False)
if not args.skip_tsne:
    fig,axs=plt.subplots(1,2,figsize=(7.3,3.4),layout='constrained')
    for E,ax,mod in [(re,axs[0],'RNA'),(ae,axs[1],'ATAC')]:
        print('Running t-SNE',mod,flush=True)
        Z=TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',random_state=2470,n_jobs=4).fit_transform(E)
        embed_plot(Z,ax,mod,'t-SNE 1','t-SNE 2')
        pd.DataFrame(dict(barcode=a['barcodes'].astype(str),cluster=C,tsne1=Z[:,0],tsne2=Z[:,1])).to_csv(out/f'{mod.lower()}_tsne.csv',index=False)
    axs[1].legend(loc='best',markerscale=2,frameon=False)
    save(fig,'observed_tsne')
