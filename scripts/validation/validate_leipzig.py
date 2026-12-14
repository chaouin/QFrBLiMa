#!/usr/bin/env python3
"""Read local LCC archives; descriptive regional surface-form corroboration."""
import argparse, csv, hashlib, io, json, math, random, re, tarfile, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[2]
SHA='7cff81d508ba129854f6f7c1a4312ec5834b93e7867bf609e005be48bb9efe6e'
IDS={'CA':'fra-ca_web_2011_1M','FR':'fra-fr_web_2011_1M'}
EXPECTED_SENTENCES=1_000_000
TOKEN=re.compile(r'[^\W_]+|[^\w\s]',re.UNICODE)
WORD=re.compile(r'^\w+$',re.UNICODE)
TRANS=str.maketrans({'’':"'",'ʼ':"'",'‐':'-','‑':'-','«':'"','»':'"','“':'"','”':'"'})
def tokens(s):
    return tuple(TOKEN.findall(' '.join(unicodedata.normalize('NFC',s).casefold().translate(TRANS).split())))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,rows,fields):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def member(t,suffix,required=True):
    matches=[m for m in t.getmembers() if m.isfile() and m.name.endswith((suffix, '-'+suffix[1:]))]
    if len(matches)!=1:
        if not matches and not required:return None
        raise ValueError(f'Expected one {suffix}, found {len(matches)}')
    return matches[0]
def lines(t,m):
    with io.TextIOWrapper(t.extractfile(m),encoding='utf-8-sig') as f:
        for line in f:
            yield line.rstrip('\r\n')
def host(s):
    try:return (urlsplit(s if '://' in s else '//'+s).hostname or '').lower().removeprefix('www.')
    except ValueError:return ''
def read_archive(path,region):
    with tarfile.open(path,'r:*') as t:
        m=member(t,'_sentences.txt'); name=Path(m.name).name
        if name not in (IDS[region]+'_sentences.txt', IDS[region]+'-sentences.txt'):
            raise ValueError(f'Expected {IDS[region]} sentence file, got {name}')
        rows={}
        for line in lines(t,m):
            i,sep,s=line.partition('\t')
            if not sep or not i.isdigit() or i in rows or not s.strip():raise ValueError(f'Invalid sentence row: {i}')
            rows[i]=s
        sources={}; links=defaultdict(set); meta={}
        sm=member(t,'_sources.txt',False); im=member(t,'_inv_so.txt',False); mm=member(t,'_meta.txt',False)
        if sm:
            for line in lines(t,sm):
                a=line.split('\t')
                if len(a)<2 or a[0] in sources:raise ValueError('Invalid source row')
                sources[a[0]]=host(a[1])
        if im and sm:
            for line in lines(t,im):
                a=line.split('\t')
                if len(a)!=2 or a[0] not in sources or a[1] not in rows:raise ValueError('Invalid source-sentence mapping')
                links[a[1]].add(sources[a[0]])
        if mm:
            for line in lines(t,mm):
                a=line.split('\t',2)
                if len(a)==3:meta[a[1]]=a[2]
                elif len(a)==2:meta[a[0]]=a[1]
        notices=[m.name for m in t.getmembers() if m.isfile() and any(x in Path(m.name).name.lower() for x in ('license','licence','readme','copyright'))]
        return rows,links,{'archive':path.name,'sha256':sha(path),'sentence_member':name,'n_sentences':len(rows),'n_sources':len(sources),'linked_sentences':len(links),'source_mapping_available':bool(sm and im),'metadata':meta,'notice_members':notices}
def matcher(forms):
    index=defaultdict(list)
    for f in sorted(forms):index[f[0]].append(f)
    return index
def hits(t,index):
    for i,x in enumerate(t):
        for f in index.get(x,()):
            if t[i:i+len(f)]==f:yield f,i
def nested(a,b):return any(a[i:i+len(b)]==b for i in range(len(a))) or any(b[i:i+len(a)]==a for i in range(len(b)))
def classify(a,b,c,d,minimum=20,region_min=5):
    if not a+b+c+d:return 'not_attested'
    if a+b+c+d<minimum or min(a+c,b+d)<region_min or min(a+b,c+d)==0:return 'insufficient_evidence'
    return 'directionally_supported' if a*d>b*c else 'directionally_reversed' if a*d<b*c else 'inconclusive'
def is_excluded(h,domains):return any(h==d or h.endswith('.'+d) for d in domains)
def run(a):
    if sha(a.benchmark)!=SHA:raise ValueError('Benchmark SHA mismatch')
    if a.out.exists():raise ValueError('Output already exists')
    with a.benchmark.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    markers={r['feature_id']:r for r in rows}
    if len(rows)!=1205 or len(markers)!=241 or len({r['concept_id'] for r in rows})!=157:raise ValueError('Unexpected benchmark dimensions')
    forms={tokens(r[k]) for r in markers.values() for k in ('marker_FI','marker_FQ')};index=matcher(forms)
    data={};links={};prov={};unique={};source_stats=[];stats=[];results=[];concord=[];counts={};disp={}
    domains={d.strip().lower().removeprefix('www.') for d in a.exclude_domain if d.strip()}
    for region,path in [('CA',a.ca_archive),('FR',a.fr_archive)]:
        data[region],links[region],prov[region]=read_archive(path,region)
        if len(data[region])!=EXPECTED_SENTENCES:
            raise ValueError(f'{region}: expected {EXPECTED_SENTENCES} sentences, found {len(data[region])}')
        uniq={}; hcounts=Counter();
        for sid,text in data[region].items():
            t=tokens(text)
            if not t:continue
            uniq.setdefault(t,sid)
            hcounts.update(links[region].get(sid,set()))
        unique[region]=uniq
        source_stats.extend(dict(region=region,host=h,linked_sentence_count=n,excluded_domain=is_excluded(h,domains)) for h,n in hcounts.most_common())
    shared=set(unique['CA']) & set(unique['FR'])
    # Match sample sizes by sentence count, not token count; rates use actual words.
    n=min(len(unique['CA']),len(unique['FR']))
    if not n:raise ValueError('Empty corpus')
    balanced={r:set(random.Random(a.seed+(0 if r=='CA' else 1)).sample(list(unique[r].values()),n)) for r in IDS}
    modes=['full_raw','full_unique_units','balanced_unique','unique_no_shared']
    if domains:
        if any(not prov[r]['source_mapping_available'] for r in IDS):raise ValueError('Source exclusion requires source mapping in both archives')
        modes.append('source_filtered_unique')
    for region in IDS:
        for mode in modes:
            c=Counter();d=Counter();nw=0;ns=0;seen=set();seen_conc=Counter(); rng=random.Random(a.seed+(0 if region=='CA' else 1)); reservoir=defaultdict(list);occ=Counter()
            for sid,text in data[region].items():
                t=tokens(text)
                if not t:continue
                if mode=='balanced_unique' and sid not in balanced[region]:continue
                if mode=='unique_no_shared' and t in shared:continue
                if mode=='source_filtered_unique':
                    hs=links[region].get(sid,set())
                    if not hs or '' in hs or any(is_excluded(h,domains) for h in hs):continue
                if mode!='full_raw':
                    if t in seen:continue
                    seen.add(t)
                ns+=1;nw+=sum(bool(WORD.fullmatch(x)) for x in t)
                hh=list(hits(t,index));c.update(f for f,i in hh);d.update({f for f,i in hh})
                if mode=='full_unique_units':
                    for f,i in hh:
                        occ[f]+=1; rec=dict(region=region,form=' '.join(f),sentence_id=sid,token_offset=i,context=' '.join(t[max(0,i-12):i+len(f)+12]),hosts=';'.join(sorted(links[region].get(sid,set()))))
                        rr=reservoir[f]
                        if len(rr)<a.concordances:rr.append(rec)
                        else:
                            j=rng.randrange(occ[f]);
                            if j<a.concordances:rr[j]=rec
            if not nw:raise ValueError(f'Empty condition {region}/{mode}')
            counts[mode,region]=c;disp[mode,region]=d;stats.append(dict(mode=mode,region=region,units_retained=ns,words=nw,units_before=len(data[region])))
            if mode=='full_unique_units':concord.extend(rec for rr in reservoir.values() for rec in rr)
    wordcounts={(r['mode'],r['region']):r['words'] for r in stats}
    for mode in modes:
        fr,ca=(mode,'FR'),(mode,'CA');nf,nc=wordcounts[fr],wordcounts[ca]
        for fid,r in sorted(markers.items()):
            m,q=tokens(r['marker_FI']),tokens(r['marker_FQ']);x,y,z,w=counts[fr][m],counts[ca][m],counts[fr][q],counts[ca][q]
            flag='indistinguishable_surface_forms' if m==q else 'nested_forms_review_required' if nested(m,q) else None
            results.append(dict(mode=mode,feature_id=fid,concept_id=r['concept_id'],domaine=r['domaine'],marker_FI=r['marker_FI'],marker_FQ=r['marker_FQ'],mfr_fr=x,mfr_ca=y,qfr_fr=z,qfr_ca=w,mfr_fr_pmw=x/nf*1e6,mfr_ca_pmw=y/nc*1e6,qfr_fr_pmw=z/nf*1e6,qfr_ca_pmw=w/nc*1e6,log2_odds_ratio=math.log2((x+.5)*(w+.5)/((y+.5)*(z+.5))),both_individual_directions=x*nc>y*nf and w*nf>z*nc,mfr_fr_units=disp[fr][m],mfr_ca_units=disp[ca][m],qfr_fr_units=disp[fr][q],qfr_ca_units=disp[ca][q],status=flag or classify(x,y,z,w),status_min10=flag or classify(x,y,z,w,10,5),status_min50=flag or classify(x,y,z,w,50,5),sense_review_required=True))
    a.out.mkdir(parents=True)
    write(a.out/'regional_preferences.csv',results,list(results[0]));write(a.out/'corpus_statistics.csv',stats,list(stats[0]));write(a.out/'source_hosts.csv',source_stats,['region','host','linked_sentence_count','excluded_domain']);write(a.out/'concordances.csv',concord,['region','form','sentence_id','token_offset','context','hosts'])
    summary=dict(benchmark_sha256=SHA,n_markers=241,collection_year=2011,expected_sentences_per_region=EXPECTED_SENTENCES,corpus_ids=IDS,corpora=prov,shared_normalized_sentences=len(shared),balanced_sentences_per_region=n,seed=a.seed,excluded_domains=sorted(domains),modes={m:dict(Counter(r['status'] for r in results if r['mode']==m)) for m in modes},notes=['Surface forms only; accents retained; no sense or inflection expansion.','All results descriptive; sentence/source dependence not modeled. No p-values.','Country labels are corpus labels, not speaker provenance.','Full_unique_units is primary; balanced_unique and unique_no_shared are sensitivity analyses.','Source exclusions are user-specified; missing source links excluded only in filtered condition.','Source host counts may overlap; not document counts. Concordances are per-form occurrence reservoir samples, keep private.','Archive metadata and hashes record provenance; license and training overlap require author verification.'])
    (a.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary['modes'],indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ca-archive',type=Path,required=True);p.add_argument('--fr-archive',type=Path,required=True);p.add_argument('--benchmark',type=Path,default=ROOT/'data/qfrblima.csv');p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--concordances',type=int,default=20);p.add_argument('--exclude-domain',action='append',default=[]);a=p.parse_args()
    if a.concordances<0:p.error('concordances must be nonnegative')
    run(a)
if __name__=='__main__':main()
