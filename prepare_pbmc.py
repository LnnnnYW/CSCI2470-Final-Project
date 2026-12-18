"""Prepare a fixed 6,000-nucleus train/test PBMC subset from the public 10x matrix."""
import argparse,json
from pathlib import Path
import numpy as np
import h5py
from scipy.sparse import csc_matrix
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
URL="https://cf.10xgenomics.com/samples/cell-arc/1.0.0/pbmc_granulocyte_sorted_10k/pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5"
def load_data(path,n=3000,seed=2470):
    with h5py.File(path,'r') as f:
        m=f['matrix']; shape=tuple(m['shape'][:])
        mat=csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=shape)
        ft=m['features/feature_type'][:]; names=m['features/name'][:]; bar=m['barcodes'][:]
    rng=np.random.default_rng(seed)
    selected=rng.choice(shape[1],min(n,shape[1]),replace=False)
    mat=mat[:,selected]
    split=int(.8*len(selected)); train=np.arange(len(selected))<split
    genes=np.where(ft==b'Gene Expression')[0]; peaks=np.where(ft==b'Peaks')[0]
    r=mat[genes,:].T.tocsr().astype(np.float32)
    depth=np.asarray(r.sum(1)).ravel()
    r=r.multiply((1e4/np.maximum(depth,1))[:,None]).tocsr()
    r.data=np.log1p(r.data)
    # Train-only variability selection; retain genes detected in >=5% training cells.
    rtr=r[train]; mu=np.asarray(rtr.mean(0)).ravel(); var=np.asarray(rtr.power(2).mean(0)).ravel()-mu**2
    detection=np.asarray((rtr>0).mean(0)).ravel(); var[detection<.05]=-np.inf
    gr=np.argsort(var)[-128:]
    R=r[:,gr].toarray()
    a=mat[peaks,:].T.tocsr().astype(np.float32); a.data[:]=1
    freq=np.asarray(a[train].mean(0)).ravel()
    ap=np.argsort(freq*(1-freq))[-256:]
    A=a[:,ap].toarray()
    # Unsupervised pseudo-contexts from training RNA only, not annotated cell types.
    mu=R[train].mean(0); sd=np.maximum(R[train].std(0),.1)
    pca=PCA(n_components=15,random_state=seed).fit((R[train]-mu)/sd)
    emb=pca.transform((R-mu)/sd)
    km=KMeans(n_clusters=4,n_init=10,random_state=seed).fit(emb[train])
    C=km.predict(emb)
    return R,A,C,train,bar[selected].astype('S'),names[genes[gr]].astype('S'),names[peaks[ap]].astype('S'),shape

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',default='data/pbmc.h5');p.add_argument('--out',default='real/pbmc_subset.npz');p.add_argument('--n',type=int,default=6000);a=p.parse_args()
    R,A,C,train,bar,genes,peaks,shape=load_data(a.input,a.n)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,rna=R,atac=A,cluster=C,train=train,barcodes=bar,genes=genes,peaks=peaks)
    conf=dict(source=URL,source_cells=int(shape[1]),source_features=int(shape[0]),subset_cells=len(R),train_cells=int(train.sum()),test_cells=int((~train).sum()),rna_features=int(R.shape[1]),atac_features=int(A.shape[1]),train_clusters=np.bincount(C[train]).tolist(),test_clusters=np.bincount(C[~train]).tolist(),rna_nonzero=float((R>0).mean()),atac_nonzero=float(A.mean()),data_seed=2470,clustering='training PCA (15 components), KMeans 4; assign test with frozen transforms')
    out.with_suffix('.json').write_text(json.dumps(conf,indent=2));print(json.dumps(conf,indent=2))
if __name__=='__main__':main()
