#!/usr/bin/env python3
"""Aggregate fixed and ten-seed baselines; compare on matched marker clusters."""
import argparse, json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.statistical_robustness import report, validate_hash, benchmark_frame

import numpy as np
import pandas as pd
import yaml
from run_baselines import ROOT, MODELS, seeds_for, digest, check

ENCODERS = ['camembert','camembertv2','moderncamembert','bert_base_cased','roberta_base']

def interval(first, second, n, seed):
    """Independent run resampling; shared marker indices across methods."""
    rng = np.random.default_rng(seed)
    result = []
    for start in range(0, n, 256):
        k = min(256, n-start)
        mi = rng.integers(0, first.shape[1], (k, first.shape[1]))
        si = rng.integers(0, len(first), (k, len(first)))
        values = first[si[:,:,None], mi[:,None,:]].mean(axis=(1,2))
        if second is not None:
            sj = rng.integers(0, len(second), (k, len(second)))
            values -= second[sj[:,:,None], mi[:,None,:]].mean(axis=(1,2))
        result.extend(values)
    return np.percentile(result, [2.5,97.5])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-root',type=Path,required=True)
    p.add_argument('--encoder-root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=20000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--permutations',type=int,default=20000)
    a=p.parse_args()
    check(a.bootstrap>0,'Bootstrap must be positive')
    cfg=yaml.safe_load((ROOT/'configs/baselines.yaml').read_text())
    benchmark=ROOT/'data/qfrblima.csv'; sha=digest(benchmark)
    validate_hash(benchmark)
    b=pd.read_csv(benchmark,dtype=str,keep_default_na=False).set_index('pair_id').sort_index()
    check(len(b)==1205 and b.index.is_unique and b.feature_id.nunique()==241 and b.groupby('feature_id').size().eq(5).all(),'Invalid benchmark')
    def read(folder, model, seed, encoder=False):
        complete=json.loads((folder/'evaluation_complete.json').read_text())
        m=json.loads((folder/'overall_metrics.json').read_text())
        for obj in (complete,m):
            check(obj['benchmark_sha256']==sha,f'Hash mismatch: {folder}')
            check(obj['training_seed']==seed,f'Seed mismatch: {folder}')
            check(obj['encoder' if encoder else 'model']==model,f'Model mismatch: {folder}')
        d=pd.read_csv(folder/'paired_predictions.csv',dtype={'pair_id':str,'feature_id':str},keep_default_na=False,float_precision='round_trip').set_index('pair_id').sort_index()
        check(d.index.equals(b.index),f'Pair mismatch: {folder}')
        for col in ['feature_id','text_FI','text_FQ']:
            check(d[col].equals(b[col]),f'{col} mismatch: {folder}')
        fi=d.score_fq_FI.to_numpy(float); fq=d.score_fq_FQ.to_numpy(float)
        check(np.isfinite(fi).all() and np.isfinite(fq).all() and ((fi>=0)&(fi<=1)&(fq>=0)&(fq<=1)).all(),f'Invalid scores: {folder}')
        if not encoder:
            fi=d.ranking_score_FI.to_numpy(float); fq=d.ranking_score_FQ.to_numpy(float)
            check(np.isfinite(fi).all() and np.isfinite(fq).all(),f'Invalid margins: {folder}')
        s=d.assign(success=fq>fi).groupby('feature_id').success.mean().sort_index()
        check(np.isclose(s.mean(),m['pairwise_FQ_higher' if encoder else 'pairwise_accuracy'],atol=1e-12,rtol=0),f'Ranking metric mismatch: {folder}')
        return m,s,(fq>fi).astype(float)
    pair_arrays={}
    rows=[]; arrays={}; marker_rows=[]; corpus_hash=None
    for model in MODELS:
        vals=[]; pair_vals=[]
        for seed in seeds_for(model,cfg):
            folder=a.baseline_root/f'{model}_seed{seed}'
            m,s,pair=read(folder,model,seed)
            pair_vals.append(pair)
            rc=json.loads((folder/'run_config.json').read_text())
            check(rc['training_seed']==seed and rc['model']==model and rc['config']==cfg,f'Configuration mismatch: {folder}')
            if corpus_hash is None: corpus_hash=rc['corpus_sha256']
            check(rc['corpus_sha256']==corpus_hash,f'Corpus mismatch: {folder}')
            vals.append(s.to_numpy())
            rows.append(dict(model=model,seed=seed,internal_val_f1=m['internal_val_f1'],internal_test_f1=m['internal_test']['f1_macro'],internal_test_accuracy=m['internal_test']['accuracy'],internal_test_roc_auc=m['internal_test']['roc_auc'],accuracy=m['accuracy'],f1_macro=m['f1_macro'],pairwise_accuracy=s.mean(),ties=m['ties'],both_correct=m['both_correct'],full=m['full'],partial=m['partial'],none=m['none'],selected_parameter=m['selected_parameter']))
            marker_rows.extend(dict(model=model,seed=seed,feature_id=i,pairwise_accuracy=v) for i,v in s.items())
        arrays[model]=np.stack(vals)
        pair_arrays[model,"strict_pairwise_accuracy"]=np.stack(pair_vals)
    per=pd.DataFrame(rows); summaries=[]
    for model in MODELS:
        g=per[per.model==model]; row={'model':model,'n_runs':len(g)}
        for col in g.select_dtypes(include='number').columns.difference(['seed']):
            row[col+'_mean']=g[col].mean(); row[col+'_sd']=g[col].std(ddof=1) if len(g)>1 else None
        row['ci_low'],row['ci_high']=interval(arrays[model],None,a.bootstrap,a.seed)
        summaries.append(row)
    a.out.mkdir(parents=True,exist_ok=True)
    summary=pd.DataFrame(summaries); summary.to_csv(a.out/'baseline_summary.csv',index=False)
    per.to_csv(a.out/'baseline_per_seed.csv',index=False)
    markers=pd.DataFrame(marker_rows); markers.to_csv(a.out/'baseline_marker_scores_per_seed.csv',index=False)
    markers.groupby(['feature_id','model']).pairwise_accuracy.mean().unstack().to_csv(a.out/'baseline_marker_scores.csv')
    robustness_contrasts=[]
    if a.encoder_root:
        comparisons=[]
        for enc in ENCODERS:
            runs=[read(a.encoder_root/f'{enc}_seed{seed}',enc,seed,True) for seed in range(42,52)]
            arr=np.stack([r[1].to_numpy() for r in runs])
            pair_arrays[enc,'strict_pairwise_accuracy']=np.stack([r[2] for r in runs])
            for base,other in arrays.items():
                robustness_contrasts.append(("encoder_vs_baseline",(enc,"strict_pairwise_accuracy"),(base,"strict_pairwise_accuracy")))
                lo,hi=interval(arr,other,a.bootstrap,a.seed)
                comparisons.append(dict(encoder=enc,baseline=base,n_encoder_runs=len(arr),n_baseline_runs=len(other),delta_encoder_minus_baseline=arr.mean()-other.mean(),ci_low=lo,ci_high=hi))
        pd.DataFrame(comparisons).to_csv(a.out/'encoder_baseline_comparisons.csv',index=False)
    report(b,pair_arrays,a.out/'robustness',a.bootstrap,a.seed,robustness_contrasts,a.permutations)
    (a.out/'analysis_config.json').write_text(json.dumps(dict(benchmark_sha256=sha,corpus_sha256=corpus_hash,bootstrap=a.bootstrap,bootstrap_seed=a.seed,ci='pointwise percentile crossed bootstrap; independent runs, paired markers; deterministic methods fixed',baseline_config=cfg),indent=2)+'\n')
    print(summary.to_string(index=False))

if __name__=='__main__': main()
