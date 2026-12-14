#!/usr/bin/env python3
"""Compare the two fixed NLI checkpoints, without additional inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from nli_common import LABELS, CONFIG, CONTROLS, config, benchmark, require, digest, categorize, cluster_ci, dump

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nli-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected-sha256',required=True)
    p.add_argument('--structural-audit',type=Path,help='Optional pair_audit.csv from structural audit')
    a=p.parse_args(); cfg=config(); b=benchmark(a.expected_sha256).set_index('pair_id').sort_index()
    joined=b.copy(); rows=[]; names=list(cfg['models'])
    for name in names:
        folder=a.nli_root/name
        completion=json.loads((folder/'evaluation_complete.json').read_text())
        s=json.loads((folder/'summary.json').read_text())
        require(completion=={'benchmark_sha256':a.expected_sha256,'model':name,'revision':cfg['models'][name]['revision']},f'Invalid completion {name}')
        require(s['benchmark_sha256']==a.expected_sha256 and s['model']==name and s['revision']==cfg['models'][name]['revision'] and s['config_sha256']==digest(CONFIG) and s['controls_sha256']==digest(CONTROLS),f'Provenance mismatch {name}')
        d=pd.read_csv(folder/'nli_predictions.csv',dtype={'pair_id':str,'feature_id':str,'concept_id':str},keep_default_na=False).set_index('pair_id').sort_index()
        require(d.index.equals(b.index),f'Pair mismatch {name}')
        for col in ('feature_id','concept_id','text_FI','text_FQ'): require(d[col].equals(b[col]),f'{col} mismatch {name}')
        for direction in ('FI_to_FQ','FQ_to_FI'):
            z=d[[f'{direction}_{k}' for k in LABELS]].to_numpy(float)
            require(np.isfinite(z).all() and ((z>=0)&(z<=1)).all() and np.allclose(z.sum(1),1,atol=1e-5),f'Invalid scores {name}')
            require(np.array_equal(np.array(LABELS)[z.argmax(1)],d[f'{direction}_label'].to_numpy()),f'Label mismatch {name}')
        status=[categorize(x,y) for x,y in zip(d.FI_to_FQ_label,d.FQ_to_FI_label)]
        require(status==d.status.tolist(),f'Status mismatch {name}')
        joined[name+'_status']=status
        for key in ('min_entailment_score','max_contradiction_score'):
            joined[name+'_'+key]=d[key]
        mutual=d.status.eq('mutual_entailment'); contradiction=d.status.eq('contradiction_detected')
        require(np.isclose(mutual.mean(),s['metrics']['mutual_entailment']['rate']) and np.isclose(contradiction.mean(),s['metrics']['contradiction_detected']['rate']),f'Metric mismatch {name}')
        rows.append({'model':name,'mutual_entailment':float(mutual.mean()),'contradiction_detected':float(contradiction.mean()),'mutual_concept_ci_low':s['metrics']['mutual_entailment']['concept_ci'][0],'mutual_concept_ci_high':s['metrics']['mutual_entailment']['concept_ci'][1],'fixed_control_accuracy':s['fixed_control_accuracy'],**{'identity_'+k:v for k,v in s['identity_entailment_by_side'].items()}})
    x,y=[joined[n+'_status'] for n in names]
    joined['both_mutual_entailment']=x.eq('mutual_entailment')&y.eq('mutual_entailment')
    joined['both_contradiction']=x.eq('contradiction_detected')&y.eq('contradiction_detected')
    joined['either_contradiction']=x.eq('contradiction_detected')|y.eq('contradiction_detected')
    joined['status_agreement']=x.eq(y)
    joined['review_priority']=np.select([joined.both_contradiction,joined.either_contradiction,~joined.both_mutual_entailment],[1,2,3],default=0)
    if a.structural_audit:
        audit=pd.read_csv(a.structural_audit,dtype=str,keep_default_na=False).set_index('pair_id').sort_index()
        require(audit.index.equals(b.index),'Structural audit pair mismatch')
        for col in ('text_FI','text_FQ','feature_id'): require(audit[col].equals(b[col]),f'Structural audit {col} mismatch')
        joined['structural_status']=audit['status']
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out/'model_summary.csv',index=False)
    joined.to_csv(a.out/'joint_predictions.csv')
    joined.loc[joined.review_priority>0].sort_values('review_priority').to_csv(a.out/'joint_review_queue.csv')
    pd.crosstab(x,y).to_csv(a.out/'model_agreement_matrix.csv')
    if a.structural_audit:
        joined.groupby('structural_status').agg(n_pairs=('feature_id','size'),both_mutual_entailment=('both_mutual_entailment','mean'),either_contradiction=('either_contradiction','mean')).to_csv(a.out/'by_structural_status.csv')
    report={'benchmark_sha256':a.expected_sha256,'n_pairs':len(joined),'models':names,'model_summary':rows,'joint_metrics':{k:{'count':int(joined[k].sum()),'rate':float(joined[k].mean()),'concept_ci':cluster_ci(joined,k,'concept_id',cfg['bootstrap_replicates'],cfg['bootstrap_seed'])} for k in ('both_mutual_entailment','both_contradiction','either_contradiction','status_agreement')},'review_priority_counts':{str(k):int(v) for k,v in joined.review_priority.value_counts().items()},'note':'Agreement is corroboration by two model checkpoints, not independent human validation. No benchmark examples are changed or removed.'}
    dump(a.out/'summary.json',report); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
