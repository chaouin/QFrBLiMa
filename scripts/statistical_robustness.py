"""Pair-weighted cluster bootstrap and dependence sensitivity; no inference.
Arrays are (runs, pairs), aligned with the benchmark's explicit pair_id order.
Concept components link concepts sharing a normalized sentence, including cross-label reuse.
"""
import hashlib, json, unicodedata
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

SHA = '7cff81d508ba129854f6f7c1a4312ec5834b93e7867bf609e005be48bb9efe6e'

def norm(s):
    return ' '.join(unicodedata.normalize('NFC', str(s)).casefold().translate(str.maketrans({'’': "'", 'ʼ': "'", '‐':'-', '‑':'-'})).split())

def benchmark_frame(b):
    b = b.reset_index() if 'pair_id' not in b.columns else b.copy()
    b = b.reset_index(drop=True)
    required=['pair_id','feature_id','concept_id','text_FI','text_FQ']
    if any(c not in b for c in required) or b[required].isna().any().any() or any(b[c].astype(str).str.strip().eq('').any() for c in required):
        raise ValueError('Missing benchmark metadata')
    if len(b)!=1205 or not b.pair_id.is_unique or b.feature_id.nunique()!=241 or b.concept_id.nunique()!=157 or not b.groupby('feature_id').size().eq(5).all() or not b.groupby('feature_id').concept_id.nunique().eq(1).all():
        raise ValueError('Unexpected benchmark dimensions or concept assignment')
    return b

def design(b):
    b=benchmark_frame(b)
    parent={x:x for x in b.concept_id}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    owners={}
    for r in b.itertuples():
        for t in (norm(r.text_FI),norm(r.text_FQ)):
            if t in owners:
                a,c=sorted((find(r.concept_id),find(owners[t])))
                parent[c]=a
            else: owners[t]=r.concept_id
    b['component_id']=[find(x) for x in b.concept_id]
    # Keep deterministic representative; preserve region labels by using ordered text pair.
    # In released dataset this removes nine intentionally reused pairs.
    seen=set(); keep=[]
    for i in sorted(range(len(b)),key=lambda i:b.pair_id.iloc[i]):
        key=(norm(b.text_FI.iloc[i]),norm(b.text_FQ.iloc[i]))
        if key not in seen: keep.append(i); seen.add(key)
    if len(keep)!=1196: raise ValueError('Unexpected number of unique normalized ordered pairs')
    full=np.arange(len(b)); unique=np.array(sorted(keep))
    return b, {'marker':(full,'feature_id'), 'concept':(full,'concept_id'), 'shared_text_component':(full,'component_id'), 'unique_pair_concept':(unique,'concept_id'), 'unique_pair_component':(unique,'component_id')}

def groups(labels):
    keys, inv=np.unique(np.asarray(labels,dtype=str),return_inverse=True)
    return keys,inv,np.bincount(inv)

def sums(x,inv,k):
    x=np.atleast_2d(np.asarray(x,dtype=float))
    if x.shape[1]!=len(inv) or not np.isfinite(x).all():raise ValueError('Invalid aligned score array')
    return np.stack([np.bincount(inv,weights=r,minlength=k) for r in x])

def bootstrap(first, labels, n=20000, seed=42, second=None, denominator=None):
    """Resample clusters jointly; runs independently per method. Ratio of sums.
    Optional denominator for single-method conditional rates (zero draws omitted)."""
    if n<1:raise ValueError('Positive repetitions required')
    keys,inv,size=groups(labels); k=len(keys)
    A=sums(first,inv,k); B=None if second is None else sums(second,inv,k)
    D=None if denominator is None else sums(denominator,inv,k)
    if D is not None and (B is not None or D.shape!=A.shape):raise ValueError('Unsupported denominator')
    rng=np.random.default_rng(seed); result=[]
    for start in range(0,n,128):
        q=min(128,n-start)
        ix=rng.integers(k,size=(q,k)); sa=rng.integers(len(A),size=(q,len(A)))
        num=A[sa[:,:,None],ix[:,None,:]].sum(axis=2).mean(axis=1)
        den=size[ix].sum(axis=1) if D is None else D[sa[:,:,None],ix[:,None,:]].sum(axis=2).mean(axis=1)
        v=np.divide(num,den,out=np.full(q,np.nan),where=den>0)
        if B is not None:
            sb=rng.integers(len(B),size=(q,len(B)))
            v-=B[sb[:,:,None],ix[:,None,:]].sum(axis=2).mean(axis=1)/den
        result.extend(v)
    result=np.asarray(result); valid=result[np.isfinite(result)]
    lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
    return float(lo),float(hi),len(valid)

def signflip(diff,labels,n,seed):
    keys,inv,size=groups(labels); d=sums(diff,inv,len(keys))[0]
    if n<1:raise ValueError('Positive permutation repetitions required')
    observed=d.sum(); rng=np.random.default_rng(seed); extreme=0
    for start in range(0,n,256):
        q=min(256,n-start); signs=2*rng.integers(2,size=(q,len(d)))-1
        extreme+=int((np.abs((signs*d).sum(axis=1))>=abs(observed)-1e-12).sum())
    return (extreme+1)/(n+1)

def holm(p):
    p=np.asarray(p,float); idx=np.argsort(p); out=np.empty_like(p)
    out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return out

def report(b, arrays, out, n=20000, seed=42, contrasts=(), permutations=20000, denominators=None):
    """arrays keyed by (model,metric), contrasts=(family,key_a,key_b).
    p-values conditional on observed runs, separate Holm family per design/family.
    No joint seed+cluster significance claim. Crossed intervals are pointwise.
    """
    b,designs=design(b); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if n<1 or permutations<1:raise ValueError('Positive repetitions required')
    denominators=denominators or {}; rows=[]; tests=[]
    arrays={k:np.atleast_2d(np.asarray(v,float)) for k,v in arrays.items()}
    if any(v.ndim!=2 or v.shape[1]!=len(b) or not np.isfinite(v).all() for v in arrays.values()): raise ValueError('Score arrays must align with all benchmark pairs')
    for name,(idx,col) in designs.items():
        labels=b[col].to_numpy()[idx]
        for (model,metric),arr in arrays.items():
            x=arr[:,idx]; d=denominators.get((model,metric)); d=None if d is None else np.atleast_2d(d)[:,idx]
            estimate=x.mean() if d is None else x.sum()/d.sum() if d.sum() else np.nan
            lo,hi,valid=bootstrap(x,labels,n,seed,denominator=d)
            rows.append(dict(model=model,metric=metric,design=name,n_pairs=len(idx),n_clusters=len(set(labels)),n_runs=len(x),estimate=estimate,low95=lo,high95=hi,valid_bootstrap_draws=valid))
        for family,ka,kb in contrasts:
            x,y=arrays[ka][:,idx],arrays[kb][:,idx]
            lo,hi,valid=bootstrap(x,labels,n,seed,second=y)
            delta=x.mean(axis=0)-y.mean(axis=0)
            tests.append(dict(family=family,model_a=ka[0],metric_a=ka[1],model_b=kb[0],metric_b=kb[1],design=name,n_pairs=len(idx),n_clusters=len(set(labels)),delta=delta.mean(),low95=lo,high95=hi,p_cluster_conditional=signflip(delta,labels,permutations,seed)))
    pd.DataFrame(rows).to_csv(out/'robustness_ci.csv',index=False)
    if tests:
        t=pd.DataFrame(tests);t['p_holm']=t.groupby(['family','design']).p_cluster_conditional.transform(holm);t.to_csv(out/'robustness_comparisons.csv',index=False)
    b[['pair_id','feature_id','concept_id','component_id']].assign(unique_pair_retained=b.index.isin(designs['unique_pair_concept'][0])).to_csv(out/'robustness_clusters.csv',index=False)
    (out/'robustness_config.json').write_text(json.dumps(dict(benchmark_sha256=SHA,bootstrap=n,permutations=permutations,seed=seed,designs={k:dict(n_pairs=len(i),n_clusters=int(b.loc[i,c].nunique())) for k,(i,c) in designs.items()},estimand='pair-weighted; ratio of cluster sums, not equal-weight concept means',intervals='pointwise percentile; independent run resampling and shared cluster resampling',tests='two-sided cluster sign flip conditional on observed runs, exchangeability assumed; Holm separately by family and design',sensitivity='retain lexicographically first pair_id per normalized ordered text pair; never change benchmark',components='transitive union of concepts sharing any normalized sentence',limitations='shared text is not the only possible dependency; inference conditional on modeling assumptions'),indent=2)+'\n')

def validate_hash(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=SHA:raise ValueError('Released benchmark SHA-256 mismatch')
