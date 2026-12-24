import check
from audit_inputs import *
from threadpoolctl import threadpool_limits
main=w/'main'
out=w/sys.argv[2];out.mkdir()
risk=pd.read_csv(main/'risk.csv',dtype={'fold':str})
counts=pd.read_csv(main/'selection_counts.csv',dtype={'fold':str})
quality=pd.read_csv(main/'quality.csv')
cov=pd.read_csv(w/'common_coverage.csv')
mapping=json.loads((w/'paired.mapping.json').read_text())
assert cov.set_index('pathway').matched.to_dict()==mapping['matched']
with np.load(w/'paired.npz',allow_pickle=False) as z:
    x,y,f,ids,names=[z[c] for c in ['X','Y','fold','ids','names']]
assert list(names)==quality.pathway.tolist()==cov.pathway.tolist()==list(counts.columns[2:])
assert np.isfinite(y).all() and x.shape==(512,768) and y.shape==(512,50)
with np.load(cache,allow_pickle=False) as z:
    assert np.array_equal(z['patient_ids'],ids) and np.array_equal(z['native'],x)
ds=pd.read_csv(folds,dtype=str)
assert np.array_equal(f,ds.fold) and np.array_equal(ids,ds.patient_id)
assert risk.shape==(144,11) and len(counts)==30 and not risk.duplicated(['k','method','fold']).any()
assert (counts.iloc[:,2:].sum(axis=1)==counts.fold.map(Counter(f))*25).all()
checks={'max_MAE_range_k50':float(risk[risk.k==50].groupby('fold').MAE.apply(np.ptp).max()),'max_abs_global_swap':float(risk[risk.method=='Global'].gain_vs_swap.abs().max())}
oracle=risk.pivot(index=['fold','k'],columns='method',values='MAE')
checks['max_oracle_excess']=float((oracle.Oracle-oracle.min(axis=1)).max())
assert max(checks.values())<1e-12
pt=rna.with_name('data_clinical_patient.txt'); st=rna.with_name('data_clinical_sample.txt')
c=pd.read_csv(pt,sep='\t',comment='#',usecols=['PATIENT_ID','CANCER_TYPE_ACRONYM'],dtype=str).set_index('PATIENT_ID').loc[ids]
s=pd.read_csv(st,sep='\t',comment='#',usecols=['SAMPLE_ID','SAMPLE_TYPE','TISSUE_SOURCE_SITE_CODE','TUMOR_TISSUE_SITE'],dtype=str).set_index('SAMPLE_ID').loc[[p+'-01' for p in ids]]
assert len(c)==len(s)==512 and (s.SAMPLE_TYPE=='Primary').all()
raw=pd.read_csv(rna,sep='\t',usecols=[p+'-01' for p in ids]).loc[:,[p+'-01' for p in ids]]
groups={'project':c.CANCER_TYPE_ACRONYM.to_numpy(),'TSS':s.TISSUE_SOURCE_SITE_CODE.to_numpy(),'tissue':s.TUMOR_TISSUE_SITE.fillna('unknown').to_numpy(),'rna_na_rows':raw.isna().sum().astype(str).to_numpy()}
groups['TSS_by_pattern']=np.array([a+'_'+b for a,b in zip(groups['TSS'],groups['rna_na_rows'])])
assert set(groups['project'])=={'COAD','READ'} and not s.TISSUE_SOURCE_SITE_CODE.isna().any()
checks['metadata_fields']={pt.name:['PATIENT_ID','CANCER_TYPE_ACRONYM'],st.name:['SAMPLE_ID','SAMPLE_TYPE','TISSUE_SOURCE_SITE_CODE','TUMOR_TISSUE_SITE']}
checks['metadata_projection_sha256']={k:hashlib.sha256(v.to_csv(lineterminator='\n').encode()).hexdigest() for k,v in [(pt.name,c),(st.name,s)]}
checks['paired_sha256']=digest(w/'paired.npz')
# Confirm single-patient raw ES against the original file for one case per fold, using the fixed gene panel.
import gseapy as gp
gs=pd.read_csv(genes,dtype=str).fillna('')
gs={key:sorted(set(gs[key].str.upper().str.strip())-{''}) for key in gs}
cols=pd.read_csv(w/'shared_rsem.tsv',sep='\t',usecols=['Hugo_Symbol','Entrez_Gene_Id'])
idx=[np.flatnonzero(f==j)[0] for j in np.unique(f)]
d=pd.read_csv(rna,sep='\t',usecols=['Hugo_Symbol','Entrez_Gene_Id']+[ids[i]+'-01' for i in idx])
# Verify original row order using both columns and the structural missingness flags.
reference=pd.read_csv(rna,sep='\t',usecols=lambda c: c.startswith('TCGA-') and c[:12] not in set(ids))
d=d.loc[~reference.isna().any(axis=1)].reset_index(drop=True)
pd.testing.assert_frame_equal(d[cols.columns],cols)
df=d.drop(columns='Hugo_Symbol').groupby(d.Hugo_Symbol.str.strip().str.upper()).mean()
assert len(df)==mapping['gene_count']
err_es=[]
for i in idx:
    result=gp.ssgsea(data=df[[ids[i]+'-01']],gene_sets=gs,outdir=None,sample_norm_method='rank',correl_norm_type='rank',min_size=15,max_size=500,permutation_num=0,weight=0.25,threads=1,no_plot=True,seed=42).res2d
    es=result.set_index('Term').loc[names,'ES'].to_numpy(float)
    err_es.append(float(abs(es-y[i]).max()))
    np.testing.assert_allclose(es,y[i],rtol=1e-6,atol=1e-6)
checks['max_abs_es_by_fold']=err_es
print(checks,flush=True)
ext=[];sub=[];vals=[];q0=[];q1=[]
with threadpool_limits(limits=1):
 for j,v in enumerate(np.unique(f)):
    a,b=np.where(f!=v)[0],np.where(f==v)[0]
    sc,m,center,sd,med=check.selectors(x[a],y[a],x[b],42+j)
    z=(y[b]-center)/sd;e=abs(z-m);null=abs(z-med)
    q0.append((e**2).sum(0));q1.append((z**2).sum(0))
    lo,hi=np.quantile(y[a],[.1,.9],axis=0)
    low=y[b]<=lo;high=y[b]>=hi;tail=low|high
    sc['Oracle']=e
    for k in [10,25,40,50]:
        mk={name:check.masks(score,k) for name,score in sc.items()}
        loss={name:(e*h).sum(1)/k for name,h in mk.items()}
        for name,h in mk.items():
            own=loss[name];swap=(e@h.mean(0))/k
            assert np.all(own+1e-12>=loss['Oracle'])
            vals.append([v,k,name,len(b),own.mean(),*((loss[t]-own).mean() for t in ['Global','Mean','Profile']),(swap-own).mean(),((null*h).sum(1)/k-own).mean(),(h.mean(0)**2).sum()/k])
            if k==25:
                assert np.array_equal(h.sum(0),counts[(counts.fold==v)&(counts.method==name)].iloc[0,2:].values)
            for label,g in [('low',low),('high',high),('extreme',tail),('middle',~tail)]:
                ext.append([v,k,name,label,g.sum(),(h&g).sum(),e[g].sum(),e[h&g].sum(),null[h&g].sum()])
            for kind,group in groups.items():
                for key in np.unique(group[b]):
                    which=group[b]==key
                    if key=='unknown':continue
                    total=(group==key).sum()
                    # Aggregate all TSS strata together, and report individual sites with >=10 cases.
                    labels=['ALL_STRATA']+([key] if total>=10 and kind!="TSS_by_pattern" else [])
                    actual=own[which];shuf=e[which]@h[which].mean(0)/k
                    for label in labels:
                        sub.append([v,k,name,kind,label,which.sum(),int(which.sum()==1),actual.sum(),shuf.sum(),loss['Profile'][which].sum()])
calc=pd.DataFrame(vals,columns=risk.columns)
pooled=[]
for (k,name),g in calc.groupby(['k','method']):
    pooled.append(['pooled',k,name,g.n.sum(),*np.average(g.iloc[:,4:],axis=0,weights=g.n)])
calc=pd.concat([calc,pd.DataFrame(pooled,columns=risk.columns)])
key=['fold','k','method']
diff=(calc.set_index(key).sort_index()-risk.set_index(key).sort_index()).abs()
assert diff.notna().all().all()
checks['max_abs_replay_risk']=float(diff.max().max())
checks['max_abs_replay_R2']=float(np.max(abs(1-np.sum(q0,axis=0)/np.sum(q1,axis=0)-quality.R2_vs_train_mean)))
assert max(checks['max_abs_replay_risk'],checks['max_abs_replay_R2'])<1e-12
def pool(rows,cols,by):
    frame=pd.DataFrame(rows,columns=cols)
    agg=frame.groupby(by,as_index=False)[cols[len(by)+1:]].sum()
    agg['fold']='pooled'
    return pd.concat([frame,agg],ignore_index=True)
t=pool(ext,['fold','k','method','range','positions','kept','all_abs','kept_abs','median_abs'],['k','method','range'])
t['retention']=t.kept/t.positions;t['MAE_all']=t.all_abs/t.positions;t['MAE_kept']=t.kept_abs/t.kept;t['MAE_median_kept']=t.median_abs/t.kept
t['MAE_rejected']=(t.all_abs-t.kept_abs)/(t.positions-t.kept)
t.drop(columns=['all_abs','kept_abs','median_abs']).to_csv(out/'extremes.csv',index=False)
u=pool(sub,['fold','k','method','grouping','level','n','singletons','own','swap','profile'],['k','method','grouping','level'])
u=u.groupby(['fold','k','method','grouping','level'],as_index=False).sum()
assert not u.duplicated(['fold','k','method','grouping','level']).any()
u=u[(u.fold=='pooled') | (u.level=='ALL_STRATA') | (u.grouping!='TSS')].copy()
assert u.n.min()>=10
u['MAE']=u.own/u.n;u['swap_MAE']=u.swap/u.n;u['gain_vs_within_swap']=(u.swap-u.own)/u.n;u['gain_vs_profile']=(u.profile-u.own)/u.n
u.drop(columns=['own','swap','profile']).to_csv(out/'within_group_swap.csv',index=False)
p=quality.merge(cov,on='pathway').merge(counts.groupby('method')[list(names)].sum().T.rename_axis('pathway').reset_index(),on='pathway')
p.to_csv(out/'pathways.csv',index=False)
checks['TSS_sites']=len(set(groups['TSS']))
checks['TSS_n10']=sum(n>=10 for n in Counter(groups['TSS']).values())
checks['TSS_covered_n']=sum(n for n in Counter(groups['TSS']).values() if n>=10)
checks['all_checks_passed']=True
(out/'verification.json').write_text(json.dumps(checks,indent=2))
print(checks)



