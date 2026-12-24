import sys, csv, platform, hashlib, json, re, zipfile
from pathlib import Path
from collections import Counter
from importlib.metadata import version
import numpy as np, pandas as pd
w=Path.cwd().parent
repo=Path(sys.argv[1])
cache=w/'patient_representations.npz'
folds=repo/'phase-m3r/outputs/phase_m1r/fixed_patient_folds.csv'
genes=repo/'.worktrees/phase-m2r2/src/phase_m2/metadata/mmp_hallmarks_signatures.csv'
rna=repo/'data/data_8/coadread_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    meta=json.loads((repo/'reports/phase7_p0_biology_prompt_audit/manifest.json').read_text(encoding='utf8'))
    known={Path(d['path']).name:d['sha256'] for d in meta['inputs']}
    paths=[cache,folds,rna,genes,repo/'B1_ICME_QuickCheck.zip',Path('check.py'),Path('test_check.py'),rna.with_name('meta_mrna_seq_v2_rsem.txt')]
    with zipfile.ZipFile(paths[4]) as zz:
        assert all(zz.read(p)==Path(p).read_bytes() for p in zz.namelist())
    audit=dict(python=sys.version,platform=platform.platform(),versions={p:version(p) for p in ['numpy','pandas','gseapy','scikit-learn','threadpoolctl','scipy']},
      sha256={p.name:digest(p) for p in paths},phase7_match={p.name:known[p.name]==digest(p) for p in paths[:4]})
    print(audit,flush=True)
    ds=pd.read_csv(folds,dtype=str); ids=ds.patient_id.tolist()
    assert list(ds)==['patient_id','fold'] and len(set(ids))==len(ids)==512
    with np.load(cache,allow_pickle=False) as f:
        p=f['patient_ids'].astype(str); x=f['native']
        audit.update(native_shape=x.shape,fold_n=dict(Counter(ds.fold)),cache_same_order=list(p)==ids,native_finite=bool(np.isfinite(x).all()),norm_range=[float(g(np.linalg.norm(x,axis=1))) for g in [np.min,np.max]],patient_order_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest())
        assert set(ids)==set(p) and x.shape==(512,768) and audit['native_finite']
    with rna.open(encoding='utf8') as fh: header=next(csv.reader(fh,delimiter='\t'))
    h=header[2:]; idx=[c for c in h if c[:12] in set(ids) and c[12:15]=='-01']
    print(header[:2],len(h),Counter(c[12:15] for c in h),len(idx),len(set(c[:12] for c in idx)),flush=True)
    a=pd.read_csv(rna,sep='\t',comment='#',low_memory=False)
    s=a.iloc[:,0].fillna('').astype(str).str.strip().str.upper()
    valid=s[~s.isin(['','NAN'])]
    audit.update(rna_first_cols=header[:2],rna_samples=len(h),sample_codes=dict(Counter(c[12:15] for c in h)),duplicate_headers=len(h)-len(set(h)),duplicate_patients=len(h)-len(set(c[:12] for c in h)),matched_primary=len(idx),outside=len(h)-len(idx),gene_rows=len(s),missing_symbols=len(s)-len(valid),duplicate_excess=len(valid)-valid.nunique(),duplicate_symbols=int((valid.value_counts()>1).sum()),unique_symbols=valid.nunique(),question_mark=int((s=='?').sum()))
    for lab,cols in [('all',h),('paired',idx)]:
        v=a[cols].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        audit[lab]=dict(negative=int((v<0).sum()),le_minus_one=int((v<=-1).sum()),min=float(np.nanmin(v)),max=float(np.nanmax(v)),nonfinite=int((~np.isfinite(v)).sum()),nonfinite_valid_symbols=int((~np.isfinite(v[valid.index])).sum()),negative_distinct=len(np.unique(v[v<0])))
    g=pd.read_csv(genes,dtype=str).fillna('')
    g2=pd.read_csv(repo/'phase-m3r/src/phase_m2/metadata/mmp_hallmarks_signatures.csv',dtype=str).fillna('')
    sets={c:set(g[c].str.strip().str.upper())-{''} for c in g}; names=set(valid)
    counts=Counter(gene for gs in sets.values() for gene in gs)
    cov=pd.DataFrame([dict(pathway=c,total=len(gs),matched=len(gs&names),coverage=len(gs&names)/len(gs),overlap_matched=sum(counts[t]>1 for t in gs&names)) for c,gs in sets.items()])
    audit.update(pathways=len(g.columns),same_as_m3r=g.equals(g2),overlapping_symbols=sum(i>1 for i in counts.values()),min_matched=int(cov.matched.min()),max_matched=int(cov.matched.max()))
    print(json.dumps(audit,indent=2))
    (w/'input_audit.json').write_text(json.dumps(audit,indent=2))
    cov.to_csv(w/'coverage.csv',index=False)
    assert all(v for k,v in audit['phase7_match'].items() if k!=folds.name) and len(idx)==512 and set(idx)=={i+'-01' for i in ids}
    assert not audit['duplicate_headers'] and audit['paired']['nonfinite']==613872 and len(sets)==50 and all(c.startswith('HALLMARK_') for c in sets)


