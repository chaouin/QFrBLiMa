#!/usr/bin/env python3
"""Descriptive surface-form corroboration; no independent sense or document inference."""
import argparse, csv, hashlib, itertools, json, math, re, subprocess, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REV='0836aa60a8f7445730d40e21a28c633530c7ee8d'
SHA='7cff81d508ba129854f6f7c1a4312ec5834b93e7867bf609e005be48bb9efe6e'
EXPECTED={'train':{'BE':121746,'CA':34003,'CH':141261,'FR':61777},'dev':{'BE':7723,'CA':171,'CH':5244,'FR':4864},'test':{'BE':15235,'CA':944,'CH':9824,'FR':10730}}
MODES={'full_raw':('train','dev','test'),'full_unique_units':('train','dev','test'),'heldout_raw':('dev','test'),'heldout_unique_units':('dev','test')}
TOKEN=re.compile(r'[^\W_]+|[^\w\s]',re.UNICODE)
WORD=re.compile(r'^\w+$',re.UNICODE)
def normalize(s):
    return ' '.join(unicodedata.normalize('NFC',s).casefold().translate(str.maketrans({'’':"'",'ʼ':"'",'‐':'-','‑':'-','«':'"','»':'"','“':'"','”':'"'})).split())
def tokens(s):
    return tuple(TOKEN.findall(normalize(re.sub(r'\$NE\$', ' ⟦MASK⟧ ',s,flags=re.I))))
def units(s):
    # Approximate boundaries; no claim of recovering original sentences/articles.
    return [u.strip() for u in re.split(r'(?<=[.!?…])\s+',s) if u.strip()]
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,rows,fields):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def read_split(root,split):
    paths=sorted((root/'data').glob('train-*.txt')) if split=='train' else [root/'data'/f'{split}.txt']
    if split=='train' and len(paths)!=6: raise ValueError('Expected six train shards')
    def lines():
        # Shards are byte chunks, not necessarily complete lines. Preserve the
        # start-shard provenance and decode only after reassembling each row.
        pending = b''
        origin = None
        for p in paths:
            with p.open('rb') as f:
                for i, chunk in enumerate(f, 1):
                    if not pending:
                        origin = (p.name, i)
                    pending += chunk
                    if pending.endswith(b'\n'):
                        yield *origin, pending.decode('utf-8').rstrip('\r\n')
                        pending = b''
        if pending:
            yield *origin, pending.decode('utf-8').rstrip('\r\n')
    with (root/'data'/f'{split}.labels').open(encoding='utf-8') as labels:
        for a,b in itertools.zip_longest(lines(),labels):
            if a is None or b is None: raise ValueError(f'Length mismatch: {split}')
            name,i,line=a
            label,sep,text=line.partition('\t')
            if not sep or label!=b.strip() or label not in EXPECTED[split]: raise ValueError(f'Label mismatch: {name}:{i}')
            # Some rows are CSV-quoted; decode only when outer quotation is present.
            if text.startswith('"') and text.endswith('"'):
                text=text[1:-1].replace('""','"')
            yield label,text,name,i

def matcher(forms):
    index=defaultdict(list)
    for form in sorted(forms): index[form[0]].append(form)
    return index

def hits(t,index):
    for i,x in enumerate(t):
        for form in index.get(x,()):
            if t[i:i+len(form)]==form: yield form,i

def classify(a,b,c,d,minimum=20,region_min=5):
    # MFr FR, MFr CA, QFr FR, QFr CA. Descriptive, no significance claim.
    if not a+b+c+d: return 'not_attested'
    if a+b+c+d<minimum or min(a+c,b+d)<region_min or min(a+b,c+d)==0: return 'insufficient_evidence'
    # Use unsmoothed cross product for direction; smoothing only for effect display.
    delta=a*d-b*c
    return 'directionally_supported' if delta>0 else 'directionally_reversed' if delta<0 else 'inconclusive'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--frecdo-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--benchmark',type=Path,default=ROOT/'data/qfrblima.csv');a=p.parse_args()
    if sha(a.benchmark)!=SHA: p.error('Benchmark SHA mismatch')
    root=a.frecdo_root; rev=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if rev!=REV: p.error('FreCDo revision mismatch')
    if subprocess.check_output(['git','-C',str(root),'status','--porcelain','--','data'],text=True).strip(): p.error('FreCDo data tree has modifications')
    if a.out.exists(): p.error('Output directory already exists')
    with a.benchmark.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    markers={r['feature_id']:r for r in rows}
    if len(rows)!=1205 or len(markers)!=241 or len({r['concept_id'] for r in rows})!=157: p.error('Unexpected benchmark dimensions')
    forms={tokens(r[k]) for r in markers.values() for k in ('marker_FI','marker_FQ')};index=matcher(forms)
    counts=defaultdict(Counter); dispersion=defaultdict(Counter); stats=defaultdict(Counter);seen=defaultdict(set); concord=[]; concord_n=Counter();labels={}
    for split in ('train','dev','test'):
        observed=Counter()
        for label,text,file,line in read_split(root,split):
            observed[label]+=1
            if label not in ('CA','FR'): continue
            for mode,parts in MODES.items():
                if split not in parts: continue
                key=(mode,label); stats[key]['segments']+=1
                for unit in units(text):
                    t=tokens(unit)
                    if not t: continue
                    stats[key]['units_before']+=1
                    # Keep regional labels separate; global normalized-unit dedup per region.
                    if mode.endswith('unique_units'):
                        if t in seen[key]: continue
                        seen[key].add(t)
                    stats[key]['units_retained']+=1
                    # Mask placeholders are not words; they remain barriers to matching.
                    stats[key]['words']+=sum(bool(WORD.fullmatch(x)) and x!='mask' for x in t)
                    h=list(hits(t,index));counts[key].update(form for form,i in h);dispersion[key].update(set(form for form,i in h))
                    if mode=='full_unique_units':
                        for form,i in h:
                            ck=(label,form)
                            if concord_n[ck]<20:
                                concord.append(dict(region=label,form=' '.join(form),split=split,file=file,line=line,token_offset=i,context=' '.join(t[max(0,i-12):i+len(form)+12])))
                                concord_n[ck]+=1
        if observed!=Counter(EXPECTED[split]): raise ValueError(f'Unexpected labels {split}: {observed}')
        labels[split]=dict(observed)
    result=[]
    for mode in MODES:
        fr,ca=(mode,'FR'),(mode,'CA');nf,nc=stats[fr]['words'],stats[ca]['words']
        for fid,r in sorted(markers.items()):
            m,q=tokens(r['marker_FI']),tokens(r['marker_FQ']); x,y,z,w=counts[fr][m],counts[ca][m],counts[fr][q],counts[ca][q]
            status=classify(x,y,z,w)
            if m==q: status='indistinguishable_surface_forms'
            nested=any(m[i:i+len(q)]==q for i in range(len(m))) or any(q[i:i+len(m)]==m for i in range(len(q)))
            if nested and m!=q: status='nested_forms_review_required'
            result.append(dict(mode=mode,feature_id=fid,concept_id=r['concept_id'],domaine=r['domaine'],marker_FI=r['marker_FI'],marker_FQ=r['marker_FQ'],mfr_fr=x,mfr_ca=y,qfr_fr=z,qfr_ca=w,mfr_fr_pmw=x/nf*1e6,mfr_ca_pmw=y/nc*1e6,qfr_fr_pmw=z/nf*1e6,qfr_ca_pmw=w/nc*1e6,log2_odds_ratio=math.log2((x+.5)*(w+.5)/((y+.5)*(z+.5))),both_individual_directions=(x*nc>y*nf and w*nf>z*nc),mfr_fr_units=dispersion[fr][m],mfr_ca_units=dispersion[ca][m],qfr_fr_units=dispersion[fr][q],qfr_ca_units=dispersion[ca][q],status=status,status_min10=classify(x,y,z,w,10,5) if not nested else status,status_min50=classify(x,y,z,w,50,5) if not nested else status,sense_review_required=True))
    a.out.mkdir(parents=True)
    write(a.out/'regional_preferences.csv',result,list(result[0]))
    st=[dict(mode=k[0],region=k[1],**v) for k,v in stats.items()];write(a.out/'corpus_statistics.csv',st,list(st[0]))
    write(a.out/'concordances.csv',concord,['region','form','split','file','line','token_offset','context'])
    summary={'benchmark_sha256':SHA,'frecdo_revision':rev,'train_shard_handling':'ordered byte concatenation before UTF-8 row decoding; exact external label alignment required','labels':labels,'n_markers':len(markers),'modes':{mode:dict(Counter(r['status'] for r in result if r['mode']==mode)) for mode in MODES},'file_sha256':{p.name:sha(p) for p in sorted((root/'data').iterdir()) if p.suffix in ('.txt','.labels')},'limitations':['Surface forms only; no inflection expansion or sense disambiguation.','Approximate sentence-like units, not original documents. Exact normalized unit dedup does not remove all overlapping or near-duplicate text and may remove legitimate repetition.','Counts are descriptive; document independence is unavailable, so no Fisher p-values or confidence intervals are claimed.','Concordances are first 20 matches per region and form, not a random sample. Keep locally.','Canadian source labels do not guarantee Quebec usage. Held-out refers to FreCDo splits, not verified independence from QFrBLiMa training.','Nested variants are flagged rather than interpreted as mutually exclusive alternatives.']}
    (a.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary['modes'],indent=2))
if __name__=='__main__': main()
