from audit_inputs import *
audit=json.loads((w/'input_audit.json').read_text())
known=json.loads((repo/'reports/phase7_p0_biology_prompt_audit/manifest.json').read_text(encoding='utf8'))
audit['fold_lf_sha256']=hashlib.sha256(folds.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
assert audit['fold_lf_sha256']==next(d['sha256'] for d in known['inputs'] if d['path'].endswith('/fixed_patient_folds.csv'))
assert all(v for k,v in audit['phase7_match'].items() if k!=folds.name)
assert digest(folds)=='7b7c6066c9d1164a43820f244593dce2e39139730d58a0077f7596c32c35a5d4'
ids=pd.read_csv(folds).patient_id.tolist()
with rna.open(encoding='utf8') as fi:
    header=fi.readline().rstrip('\n').split('\t')
    paired=[i for i in range(2,len(header)) if header[i][:12] in ids]
    outside=[i for i in range(2,len(header)) if header[i][:12] not in ids]
    assert len(paired)==512 and {header[i] for i in paired}=={i+'-01' for i in ids}
    assert len(outside)==80 and not audit['duplicate_headers']
    # Define the common assay rows from missingness flags in non-study columns only.
    rows=[]
    for line in fi:
        r=line.rstrip('\n').split('\t')
        assert len(r)==len(header)
        rows.append((not any(r[i]=='NA' for i in outside),line))
keep=np.array([ok for ok,line in rows])
a=pd.read_csv(rna,sep='\t',low_memory=False); v=a.iloc[:,2:]
m=v.isna().to_numpy()
assert np.array_equal(m,(~keep[:,None]) & m.any(0)[None,:]) and (~keep).sum()==3024
assert np.isfinite(v.loc[keep].to_numpy()).all()
assert sum(line.rstrip('\n').split('\t')[2:].count('NA') for ok,line in rows if not ok)==m.sum()
out=w/'shared_rsem.tsv'
with out.open('x',encoding='utf8',newline='') as fo:
    fo.write('\t'.join(header)+'\n')
    fo.writelines(line for ok,line in rows if ok)
s=a.iloc[:,0].fillna('').str.strip().str.upper()
old=set(s)-{''}; new=set(s[keep])-{''}
g=pd.read_csv(genes,dtype=str).fillna('')
sets={c:set(g[c].str.strip().str.upper())-{''} for c in g}
cnt=Counter(t for gs in sets.values() for t in gs)
cov=pd.DataFrame([dict(pathway=c,total=len(gs),raw_matched=len(gs&old),matched=len(gs&new),lost=len(gs&(old-new)),coverage=len(gs&new)/len(gs),overlap_matched=sum(cnt[t]>1 for t in gs&new)) for c,gs in sets.items()])
assert len(sets)==50 and cov.matched.min()>=15
cov.to_csv(w/'common_coverage.csv',index=False)
audit['panel']=dict(sha256=digest(out),rows=int(keep.sum()),symbols=len(new),removed_rows=int((~keep).sum()),blank=int((s[keep]=='').sum()),duplicate_excess=int((s[keep]!='').sum()-len(new)),outside_pattern_n=int(m.any(0).sum()-203),negative_retained=int((v.loc[keep,[i+'-01' for i in ids]]<0).sum().sum()),mask_counts={str(k):int(n) for k,n in v[[i+'-01' for i in ids]].isna().sum().value_counts().items()},lost_hallmark_symbols=len((old-new)&set(cnt)),matched_unique=len(new&set(cnt)),matched_overlapping=sum(cnt[t]>1 for t in new),min_matched=int(cov.matched.min()),max_matched=int(cov.matched.max()),min_coverage=float(cov.coverage.min()),max_coverage=float(cov.coverage.max()))
print(audit['panel'])
(w/'verified_inputs.json').write_text(json.dumps(audit,indent=2))


