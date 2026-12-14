#!/usr/bin/env python3
"""Compare FreCDo and Leipzig descriptive surface-form results, without pooling counts."""
import argparse,csv,json
from collections import Counter
from pathlib import Path
SHA='7cff81d508ba129854f6f7c1a4312ec5834b93e7867bf609e005be48bb9efe6e'
MODE='full_unique_units'
DIRECTIONS={'directionally_supported','directionally_reversed','inconclusive'}
def load(p):
    meta=json.loads((p/'summary.json').read_text())
    if meta.get('benchmark_sha256')!=SHA:raise ValueError(f'Benchmark SHA mismatch: {p}')
    with (p/'regional_preferences.csv').open(encoding='utf-8-sig',newline='') as f:rows=[r for r in csv.DictReader(f) if r['mode']==MODE]
    result={r['feature_id']:r for r in rows}
    if len(rows)!=241 or len(result)!=241:raise ValueError(f'Expected 241 unique markers: {p}')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--frecdo',type=Path,required=True);p.add_argument('--leipzig',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    f,l=load(a.frecdo),load(a.leipzig)
    if f.keys()!=l.keys():raise ValueError('Marker coverage differs')
    rows=[]
    for k in sorted(f):
        x,y=f[k],l[k]
        for col in ('concept_id','marker_FI','marker_FQ','domaine'):
            if x[col]!=y[col]:raise ValueError(f'Metadata mismatch {k}/{col}')
        fs,ls=x['status'],y['status'];eligible=fs in DIRECTIONS and ls in DIRECTIONS
        rows.append(dict(feature_id=k,concept_id=x['concept_id'],marker_FI=x['marker_FI'],marker_FQ=x['marker_FQ'],frecdo_status=fs,leipzig_status=ls,frecdo_lor=x['log2_odds_ratio'],leipzig_lor=y['log2_odds_ratio'],both_eligible=eligible,both_supported=fs==ls=='directionally_supported',direction_agrees=fs==ls if eligible else '',sense_review_required=True))
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'cross_corpus_markers.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    n=sum(r['both_eligible'] for r in rows);s=sum(r['both_supported'] for r in rows)
    summary=dict(benchmark_sha256=SHA,n_markers=241,mode=MODE,frecdo_status=dict(Counter(r['frecdo_status'] for r in rows)),leipzig_status=dict(Counter(r['leipzig_status'] for r in rows)),both_eligible=n,both_supported=s,both_supported_all_rate=s/241,both_supported_eligible_rate=s/n if n else None,direction_agreement_eligible_rate=sum(r['direction_agrees'] is True for r in rows)/n if n else None,notes=['Descriptive surface-form agreement only; no counts pooled.','FreCDo approximate units and Leipzig sentences differ.','Source independence and sense agreement have not been established.'])
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
