from check import *
import tempfile,itertools
rng=np.random.default_rng(123)
n=150;d=50
e=rng.uniform(size=(4,d));mk=masks(rng.normal(size=e.shape),25)
explicit=np.mean([(e*mk[list(p)]).sum(1)/25 for p in itertools.permutations(range(4))],axis=0)
assert np.allclose(explicit,report_one(e,e,mk,25)[:,1])
demo1=demo();assert demo1['mean_only']<min(demo1['fixed'],demo1['shuffled_expected'])
with tempfile.TemporaryDirectory() as tmp:
    r=Path(tmp)
    ids=['TCGA-AA-%04d'%i for i in range(n)]
    sym=['GENE%04d'%i for i in range(600)]
    np.savez(r/'x.npz',patient_ids=np.asarray(ids),native=rng.normal(size=(n,52)))
    pd.DataFrame(dict(patient_id=ids,fold=np.arange(n)%5)).to_csv(r/'f.csv',index=False)
    pd.DataFrame({'Hugo_Symbol':sym,'Entrez_Gene_Id':np.arange(len(sym)),
        **{p+'-01':rng.uniform(size=len(sym)) for p in ids}}).to_csv(r/'r.tsv',sep='\t',index=False)
    pd.DataFrame({'HALLMARK_'+str(j):rng.choice(sym,24,replace=False) for j in range(d)}).to_csv(r/'g.csv',index=False)
    prepare(r/'x.npz',r/'f.csv',r/'r.tsv',r/'g.csv',r/'out.npz',n)
    with np.load(r/'out.npz',allow_pickle=False) as z:
        df,counts,r2=pilot(z['X'],z['Y'],z['fold'])
    assert len(df)==144 and (counts.iloc[:,2:].sum(axis=1)==n//5*25).all()
    assert np.allclose(df[df.k==50].gain_vs_global,0)
    assert np.allclose(df[df.method=='Global'].gain_vs_swap,0)
    assert (df[df.method=='Oracle'].gain_vs_global>=-1e-9).all()
    print('PASS synthetic end-to-end, list permutation identity, 5 folds, 50 targets, 4 budgets.')
