"""B1 pilot: fixed predictions, OOF selectors. Reports only aggregate results."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[v]='1'
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

def validate(ok,msg):
    if not ok: raise ValueError(msg)

def prepare(cache,folds,rna,genes,out,expected):
    import gseapy as gp
    split=pd.read_csv(folds,dtype={'patient_id':str})
    ids=split.patient_id.str.strip().str.upper()
    validate(ids.is_unique and ids.str.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}').all(),'Require unique TCGA IDs')
    validate(split.fold.notna().all() and split.fold.nunique()==5 and len(ids)==expected,'Wrong fold or patient count')
    with np.load(cache,allow_pickle=False) as z:
        x=pd.DataFrame(z['native'],index=pd.Index(z['patient_ids'].astype(str)).str.strip().str.upper())
    validate(x.index.is_unique and set(x.index)==set(ids),'Mismatched TITAN cohort')
    x=x.loc[ids].to_numpy(dtype=float)
    validate(np.isfinite(x).all() and (np.linalg.norm(x,axis=1)>0).all(),'Invalid features')
    raw=pd.read_csv(rna,sep='\t',comment='#',low_memory=False)
    sym=raw.iloc[:,0].fillna('').astype(str).str.strip().str.upper()
    validate(raw.columns[0].lower() in ['hugo_symbol','hugo_gene_symbol','gene_symbol'],'Verify RNA table format')
    colmap={k:[] for k in ids}
    for c in raw.columns[2:]:
        name=c.upper()
        if name[:12] in colmap and name[12:15]=='-01': colmap[name[:12]].append(c)
    validate(all(colmap.values()),'Missing primary sample(s). Audit before changing cohort.')
    a=pd.DataFrame({k:raw[v].apply(pd.to_numeric,errors='coerce').mean(axis=1) for k,v in colmap.items()})
    a=a.groupby(sym,sort=True).mean().drop(index=['','NAN'],errors='ignore')
    # Only ranks within each patient are used. No cohort-level normalization.
    validate(np.isfinite(a.to_numpy()).all(),'Incomplete expression: audit first, do not impute across test patients.')
    s=pd.read_csv(genes,dtype=str).fillna('')
    gs={c:sorted(set(s[c].str.strip().str.upper())-{''}) for c in s}
    matched={c:len(set(v).intersection(a.index)) for c,v in gs.items()}
    validate(len(gs)==50 and min(matched.values())>=15,'Gene mapping failure')
    def scores(df):
        t=gp.ssgsea(data=df,gene_sets=gs,outdir=None,sample_norm_method='rank',
            correl_norm_type='rank',min_size=15,max_size=500,permutation_num=0,
            weight=0.25,threads=1,no_plot=True,seed=42).res2d
        return t.pivot(index='Name',columns='Term',values='ES').loc[df.columns,list(gs)].to_numpy(float)
    y=scores(a)
    validate(np.isfinite(y).all() and np.allclose(y[:1],scores(a.iloc[:,:1]),rtol=1e-6,atol=1e-6),'Check single-sample ES')
    np.savez_compressed(out,X=x,Y=y,fold=split.fold.to_numpy(dtype=str),ids=ids.to_numpy(dtype=str),
                        names=np.asarray(list(gs)))
    out.with_suffix('.mapping.json').write_text(json.dumps(dict(patient_count=len(ids),gene_count=len(a),
        matched=matched,gseapy=gp.__version__,score='raw ES',signature_sha256=hashlib.sha256(genes.read_bytes()).hexdigest()),indent=2))

def norm(x):
    return x/np.maximum(1e-12,np.linalg.norm(x,axis=1,keepdims=True))

def predict(x,y,u):
    # Only the reference patients contribute RNA, scaling and nearest neighbors.
    center=y.mean(0); sd=y.std(0)
    validate(sd.min()>1e-10,'Near-constant pathway')
    z=(y-center)/sd
    x,u=norm(x),norm(u)
    mu=Ridge(alpha=1.,solver='cholesky').fit(x,z).predict(u)
    sim=u@x.T
    f=[]
    for k in (10,30):
        idx=np.argsort(-sim,axis=1,kind='stable')[:,:k]
        neighbors=z[idx]
        f.extend([neighbors.std(1),abs(neighbors.mean(1)-mu),
                  np.broadcast_to(np.take_along_axis(sim,idx,axis=1).mean(1)[:,None],mu.shape)])
    return mu,np.stack(f,-1),center,sd,np.median(z,axis=0)

def features(mu,aux):
    n,d=mu.shape
    repeated=lambda v:np.broadcast_to(v[:,None],(n,d))
    simple=np.stack([np.broadcast_to(np.arange(d),(n,d)),mu,abs(mu),mu**2,
                     repeated(mu.mean(1)),repeated(mu.std(1)),repeated(abs(mu).mean(1))],-1)
    all_mu=np.broadcast_to(mu[:,None,:],(n,d,d))
    full=np.concatenate([simple,all_mu],axis=-1)
    return [simple,full,np.concatenate([full,aux],axis=-1)]

def selectors(x,y,u,seed):
    n,d=y.shape
    mu=np.empty_like(y); err=np.empty_like(y); fields=np.empty((n,d,6))
    for a,b in KFold(4,shuffle=True,random_state=seed).split(x):
        m,t,c,s,_=predict(x[a],y[a],x[b])
        mu[b]=m;fields[b]=t;err[b]=abs((y[b]-c)/s-m)
    test,aux,c,s,med=predict(x,y,u)
    scores={'Global':np.broadcast_to(err.mean(0),test.shape),'NeighborSD':aux[:,:,3]}
    for key,tr,te in zip(['Mean','Profile','Profile+Neighbors'],features(mu,fields),features(test,aux)):
        h=HistGradientBoostingRegressor(categorical_features=[0],early_stopping=False,
           max_iter=70,max_leaf_nodes=9,min_samples_leaf=75,l2_regularization=3,random_state=seed)
        h.fit(tr.reshape(-1,tr.shape[-1]),err.ravel())
        scores[key]=h.predict(te.reshape(-1,te.shape[-1])).reshape(test.shape)
    return scores,test,c,s,med

def masks(scores,k):
    return np.argsort(np.argsort(scores,axis=1,kind='stable'),axis=1,kind='stable')<k

def report_one(err,null,mask,k):
    # Exact expected loss after an independent random within-fold permutation of lists.
    own=(err*mask).sum(1)/k
    swap=(err@mask.mean(0))/k
    base=(null*mask).sum(1)/k
    return np.column_stack([own,swap,base,mask.mean(0).dot(mask.mean(0))*np.ones(len(err))/k])

def pilot(x,y,f,seed=42):
    validate(len(x)==len(y)==len(f) and y.shape[1]==50 and np.unique(f).size==5,'Expected 5 folds and 50 targets')
    validate(np.isfinite(x).all() and np.isfinite(y).all(),'Nonfinite inputs')
    data={}; quality=[];counts=[]
    for j,v in enumerate(np.unique(f)):
        a,b=np.where(f!=v)[0],np.where(f==v)[0]
        validate(len(a)>60 and len(b)>=2,'Fold too small')
        scores,m,c,s,med=selectors(x[a],y[a],x[b],seed+j)
        z=(y[b]-c)/s; err=abs(z-m); null=abs(z-med)
        quality.append(np.column_stack([(z-m)**2,z**2]))
        scores['Oracle']=err
        for k in (10,25,40,50):
            for name,sc in scores.items():
                mk=masks(sc,k)
                t=report_one(err,null,mk,k)
                if k==50: validate(np.allclose(t[:,0],err.mean(1)),'All-coverage invariance failed')
                data.setdefault((k,name),[]).append(t)
                if k==25:
                    counts.append([str(v),name,*mk.sum(0).tolist()])
    result=[]
    for (k,key),arr in data.items():
        for fi,t in enumerate(arr+[np.concatenate(arr)]):
            get=lambda name: (data[k,name][fi] if fi<5 else np.concatenate(data[k,name]))[:,0]
            own=t[:,0]
            delta=[get(z)-own for z in ['Global','Mean','Profile']]
            result.append(dict(fold=str(np.unique(f)[fi]) if fi<5 else 'pooled',k=k,method=key,n=len(t),
                MAE=own.mean(),gain_vs_global=delta[0].mean(),gain_vs_mean=delta[1].mean(),
                gain_vs_profile=delta[2].mean(),gain_vs_swap=(t[:,1]-own).mean(),
                gain_vs_median_same_mask=(t[:,2]-own).mean(),list_overlap=t[0,3] if fi<5 else t[:,3].mean()))
    a,b=np.hsplit(np.concatenate(quality),2)
    return pd.DataFrame(result),pd.DataFrame(counts),1-a.sum(0)/b.sum(0)

def demo(seed=42):
    rng=np.random.default_rng(seed);n=512;d=50;k=25
    mu=rng.normal(size=(n,d))
    scale=.25+np.linspace(0,.4,d)[None,:]+.7*abs(mu)
    err=abs(scale*rng.normal(size=(n,d)))
    global_loss=err[:,:k].mean()
    t=report_one(err,np.zeros_like(err),masks(scale,k),k)
    return dict(simulated=True,information='pathway ID and predicted value ONLY',seed=seed,
                fixed=float(global_loss),mean_only=float(t[:,0].mean()),shuffled_expected=float(t[:,1].mean()))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('demo')
    q=sub.add_parser('prepare')
    for key in ('cache','folds','rna','genes','out'):q.add_argument('--'+key,type=Path,required=True)
    q.add_argument('--expected',type=int,default=512)
    z=sub.add_parser('run');z.add_argument('data',type=Path);z.add_argument('output',type=Path)
    a=vars(p.parse_args());cmd=a.pop('cmd')
    if cmd=='demo':print(json.dumps(demo(),indent=2));return
    if cmd=='prepare':
        validate(a['out'].suffix=='.npz' and not a['out'].exists(),'Use a new local .npz file')
        a['out'].parent.mkdir(parents=True,exist_ok=True);prepare(**a);return
    with np.load(a['data'],allow_pickle=False) as z:
        x,y,f,ids,names=[z[key] for key in ('X','Y','fold','ids','names')]
    validate(len(ids)==len(set(ids))==len(y) and len(set(names))==50,'ID or pathway mismatch')
    out=a['output'];out.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=1):
        r,c,r2=pilot(x.astype(float),y.astype(float),f)
    r.to_csv(out/'risk.csv',index=False)
    c.columns=['fold','method',*names];c.to_csv(out/'selection_counts.csv',index=False)
    pd.DataFrame(dict(pathway=names,R2_vs_train_mean=r2)).to_csv(out/'quality.csv',index=False)
    print(r[(r.k==25)&(r.fold=='pooled')].round(5).to_string(index=False))
if __name__=='__main__':main()
